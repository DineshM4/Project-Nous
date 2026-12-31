"""Immutable SQLite snapshots and versioned Qdrant manifests."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import unicodedata
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ingestion import ingest_papers, scifact
from ingestion.errors import InvalidSnapshot
from ingestion.contracts import MAX_BLOCK_UTF8_BYTES, PaperLocation, RecordLocation, checksum, digest

from . import dense, qdrant_index, snapshot
from .snapshot import write_database_rows


FTS_INTEGRITY_CHECK = "INSERT INTO chunks_fts(chunks_fts, rank) VALUES ('integrity-check', 1)"


def lexical_query(text):
    """Quote literal terms for a parameterized FTS5 MATCH query. Empty input has no hits."""
    text = unicodedata.normalize("NFC", text)
    return " OR ".join(f'"{term}"' for term in re.findall(r"[^\W_]+", text, re.UNICODE))


@dataclass
class SearchIndex:
    db: sqlite3.Connection
    manifest: dict
    dense: "dense.DenseRows | None" = None
    qdrant_collection: str | None = None


def _pdf_sources(source, documents):
    dataset = source["dataset_id"]
    manifest = ingest_papers.pdf_manifest(dataset)
    if ingest_papers.pdf_metadata(dataset, manifest) != (source, documents):
        raise ValueError("PDF snapshot differs from current permissions, parser or attribution")
    return {paper.paper_version_id: paper for paper in manifest.papers}


def _check_native(source, documents, passages):
    dataset = source["dataset_id"]
    papers = _pdf_sources(source, documents) if dataset in ingest_papers.PDF_DATASETS else None
    for record in passages:
        key, parent, text = record["passage_id"], record["document_id"], record["text"]
        if hashlib.sha256(text.encode()).hexdigest() != record["content_sha256"]:
            raise ValueError(f"content hash mismatch for passage {key}")
        loc = record.get("locator")
        if papers is not None:
            page = PaperLocation.model_validate(loc)
            pdf = papers[parent].pdf
            if (page.revision != parent or page.value > pdf.pin.page_count
                    or page.source_link != f"{pdf.versioned_url or pdf.path}#page={page.value}"):
                raise ValueError("invalid PDF locator")
            if len(text.encode()) > MAX_BLOCK_UTF8_BYTES:
                raise ValueError("PDF passage exceeds the block byte limit")
        else:
            record_location = RecordLocation.model_validate(loc)
            if record_location.record_id != parent:
                raise ValueError("invalid dataset locator")
            if dataset == scifact.DATASET:
                title = documents[parent]["title"]
                fields = {"title": (0, len(title)), "text": (len(title) + 1, len(text))}
                if (not text.startswith(title + "\n") or record_location.fields != fields
                        or record_location.release != source["archive_sha256"]):
                    raise ValueError("invalid SciFact release or field boundaries")
    if dataset == ingest_papers.FULL_PAPERS:
        # Every physical page in these eight pinned revisions contains extractable text.
        expected = {(doc, page) for doc, paper in papers.items() for page in range(1, paper.pdf.pin.page_count + 1)}
        if {(p["document_id"], p["locator"]["value"]) for p in passages} != expected:
            raise ValueError("incomplete full-paper page coverage")


def _verify_rows(db, meta):
    rows = snapshot.read_rows(db)
    if db.execute("PRAGMA foreign_key_check").fetchone() or digest(rows) != meta["chunks_sha256"]:
        raise InvalidSnapshot("snapshot foreign key or logical checksum mismatch")
    documents, originals = snapshot.verify(rows, meta["source"], meta.get("dense", {}).get("native_windows"))
    if originals:
        _check_native(meta["source"], documents, originals)
        originals.sort(key=lambda p: p["passage_id"])
        if digest([documents, originals]) != meta["records_sha256"]:
            raise InvalidSnapshot("source record checksum mismatch")
    elif meta["records_sha256"] != meta["chunks_sha256"]:
        raise InvalidSnapshot("private source checksum mismatch")
    ids = tuple(row[1] for row in rows["chunks"])
    if (len(documents) != meta["document_count"] or len(ids) != meta["passage_count"]
            or ids != tuple(sorted(ids)) or not ids or digest(ids) != meta["row_map_sha256"]):
        raise InvalidSnapshot("lexical bundle row map or source version mismatch")
    return ids, tuple(row[2] for row in rows["chunks"])


def _read_artifacts(directory):
    """Check the manifest and file contents before trusting a row mapping."""
    files = list(directory.iterdir())
    names = {p.name for p in files}
    base = {"index.sqlite", "bundle.json"}
    if directory.is_symlink() or names not in (base, base | {"documents.npy"}):
        raise InvalidSnapshot("expected a complete SQLite bundle")
    path = directory / "index.sqlite"
    manifest_path = directory / "bundle.json"
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise InvalidSnapshot("bundle artifacts must be regular files")
    meta = json.loads(manifest_path.read_bytes())
    if not isinstance(meta, dict) or not isinstance(meta.get("source"), dict):
        raise InvalidSnapshot("invalid lexical bundle manifest")
    if (meta.get("version") == 3 and "dense" in meta) != ("documents.npy" in names):
        raise InvalidSnapshot("incomplete dense bundle or unexpected vector file")
    if not isinstance(meta["source"].get("boundaries", {}), dict):
        raise InvalidSnapshot("invalid source boundaries")
    if "dense" in meta and (not isinstance(meta["dense"], dict)
                            or not isinstance(meta["dense"].get("native_windows", {}), dict)):
        raise InvalidSnapshot("invalid dense manifest")
    dataset = meta["source"].get("dataset_id")
    if dataset == "nous-approved-papers":
        raise InvalidSnapshot("Excerpt indexes are retired. Use the full-text index from 'build papers'.")
    if not isinstance(dataset, str) or not dataset.strip():
        raise InvalidSnapshot("missing dataset ID")
    if meta.get("mode") != "lexical" or meta.get("tokenizer") != "unicode61" or meta.get("version") not in (3, 4):
        raise InvalidSnapshot("incompatible bundle, rebuild into schema v3 lexical or v4 dense")
    if meta["version"] == 4:
        info = meta.get("dense", {})
        dense.profile(info.get("encoder"))
        if (set(info) - {"encoder", "base", "native_windows", "attempt", "config", "points", "legacy_bundle"}
                or info.get("config") != qdrant_index.configuration(meta)
                or info.get("points") != meta["passage_count"]
                or not re.fullmatch("[0-9a-f]{32}", info.get("attempt", ""))
                or not re.fullmatch("[0-9a-f]{64}", info.get("base", ""))
                or not re.fullmatch("[0-9a-f]{64}", meta.get("vectors_sha256", ""))
                or meta.get("manifest_sha256") != digest({k: v for k, v in meta.items() if k != "manifest_sha256"})):
            raise InvalidSnapshot("dense manifest changed")
        identity = {k: v for k, v in meta.items() if k not in ("bundle_id", "vectors_sha256", "manifest_sha256")}
    else:
        identity = {k: v for k, v in meta.items() if k != "bundle_id"}
        if "dense" in meta:
            dense.profile(meta["dense"]["encoder"])
    if meta.get("bundle_id") != digest(identity) or checksum(path) != meta.get("sqlite_sha256"):
        raise InvalidSnapshot("lexical bundle checksum mismatch")
    return meta


def read_database(directory):
    uri = (directory / "index.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    return closing(sqlite3.connect(uri, uri=True))


@contextmanager
def open_index(directory):
    directory = Path(directory)
    meta = _read_artifacts(directory)
    with read_database(directory) as db:
        ids, document_ids = _verify_rows(db, meta)
        # FTS5 checks its postings against the content table via a write command.
        # Run it on a disposable copy so the published database stays immutable.
        with closing(sqlite3.connect(":memory:")) as check:
            db.backup(check)
            try:
                check.execute(FTS_INTEGRITY_CHECK)
            except sqlite3.Error as exc:
                raise ValueError("invalid lexical FTS5 index") from exc
        # A legacy snapshot can still serve BM25. Only the offline importer opens its matrix.
        rows = dense.DenseRows(ids, document_ids) if meta["version"] == 4 else None
        yield SearchIndex(db, meta, rows)


def build_lexical(output, source, documents, passages):
    """Publish only a verified, complete build. Matching retries verify the existing output."""
    output = Path(output)
    passages = sorted(passages, key=lambda p: p["document_id"])
    if not passages:
        raise ValueError("cannot index an empty corpus")
    for key, document in documents.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("invalid document ID")
        if not document.get("attribution") or not document.get("license") or not document.get("reuse"):
            raise ValueError(f"missing attribution, license or reuse decision for {key}")
    for passage in passages:
        if not passage["passage_id"].strip() or not passage["text"].strip():
            raise ValueError("empty passage ID or text")
        if passage["document_id"] not in documents:
            raise ValueError(f"unknown parent for passage {passage['passage_id']}")
    if not source.get("dataset_id"):
        raise ValueError("missing dataset ID")
    _check_native(source, documents, passages)
    original = digest([documents, sorted(passages, key=lambda p: p["passage_id"])])
    return build_rows(output, source, snapshot.native(documents, passages), original)


def build_rows(output, source, rows, original=None):
    logical = snapshot.finalize(rows)
    meta = {
        "version": 3, "mode": "lexical", "tokenizer": "unicode61", "source": source,
        "document_count": len(rows["documents"]), "passage_count": len(rows["chunks"]),
        "row_map_sha256": digest([r[1] for r in rows["chunks"]]),
        "chunks_sha256": logical, "records_sha256": original or logical,
    }
    if output.exists() or output.is_symlink():
        with open_index(output) as index:
            if "dense" in index.manifest or any(index.manifest[key] != val for key, val in meta.items()):
                raise ValueError("different corpus or configuration at output; choose a new directory")
            return index.manifest

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "index"
        stage.mkdir()
        db_path = stage / "index.sqlite"
        with closing(sqlite3.connect(db_path)) as db, db:
            write_database_rows(db, rows)
        meta["sqlite_sha256"] = checksum(db_path)
        return _publish(stage, output, meta)


def _publish(stage, output, meta):
    if "dense" in meta:
        meta["manifest_sha256"] = digest(meta)
    else:
        meta["bundle_id"] = digest(meta)
    (stage / "bundle.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if "dense" in meta:
        stored = _read_artifacts(stage)
        if stored != meta:
            raise ValueError("staged dense manifest changed")
        dataset = meta["source"]["dataset_id"]
        if dataset == scifact.DATASET and not scifact.matches_release(meta["source"]):
            raise ValueError("unexpected SciFact release")
        if dataset in ingest_papers.PDF_DATASETS:
            manifest = ingest_papers.pdf_manifest(dataset)
            if ingest_papers.pdf_metadata(dataset, manifest)[0] != meta["source"]:
                raise ValueError("pinned PDF manifest changed during encoding")
    else:
        with open_index(stage) as checked:
            stored = checked.manifest
            if stored != meta:
                raise ValueError("staged lexical manifest changed")
    stage.rename(output)
    return stored


def add_dense(source, output, model="minilm", *, window_profile=None, track=None):
    """Derive bounded native children when necessary. Preserve whole-record lexical controls."""
    from .token_windows import TokenBudget

    if model not in dense.PROFILES:
        raise ValueError("Unsupported encoder. Build a fresh index with minilm or bge-base.")
    if window_profile not in (None, "minilm", model):
        raise ValueError("incompatible window profile")
    spec = dense.PROFILES[model]
    output = Path(output)
    with open_index(source) as index:
        if "dense" in index.manifest:
            raise ValueError("expected a lexical-only source")
        dataset = index.manifest["source"]["dataset_id"]
        if index.manifest["source"].get("transform") == "private-pdf-v1" and track is None:
            raise ValueError("use library build for private data")
        windows = None
        if dataset in (ingest_papers.FULL_PAPERS, scifact.DATASET):
            budget = TokenBudget.for_model(window_profile or "minilm")
            windows = {"tokenizer": budget.identity, "limit": budget.limit}
        elif window_profile is not None:
            raise ValueError("window profile applies only to native paper and SciFact records")
        if output.exists() or output.is_symlink():
            with open_index(output) as existing:
                info = existing.manifest.get("dense", {})
                if info.get("base") != index.manifest["bundle_id"] or info.get("encoder") != spec:
                    raise ValueError("different source or encoder at output")
                if info.get("native_windows") != windows:
                    raise ValueError("different window profile at output, use a fresh directory")
                qdrant_index.verify(existing)
                with staging(output):
                    return existing.manifest
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            base = Path(tmp) / "bounded"
            if windows:
                documents, passages = snapshot.verify(snapshot.read_rows(index.db), index.manifest["source"])
                rows = snapshot.native(documents, passages, budget)
                build_rows(base, index.manifest["source"], rows, index.manifest["records_sha256"])
                with open_index(base) as bounded:
                    return _encode(bounded, base, output, spec, index.manifest["bundle_id"], windows, track)
            return _encode(index, Path(source), output, spec, index.manifest["bundle_id"], None, track)


def _encode(index, source, output, spec, base, windows, track):
    def batches():
        cursor = index.db.execute("SELECT text FROM chunks ORDER BY rowid")
        while texts := cursor.fetchmany(spec["batch_size"]):
            batch = dense.encode([text for text, in texts], query=False, contract=spec)
            dense.check_vectors(batch, len(texts), spec["width"])
            yield batch

    meta = dense_manifest(index.manifest, spec, base, windows)
    return store_dense(index, source, output, meta, batches(), track)


def dense_manifest(source, spec, base, windows, *, attempt=None, legacy=None):
    # Resolve collection identity before upload. Seal the verified vector digest separately.
    meta = {k: v for k, v in source.items() if k not in ("bundle_id", "dense")}
    info = dict(encoder=spec, base=base, points=meta["passage_count"], attempt=attempt or uuid4().hex)
    if windows:
        info["native_windows"] = windows
    if legacy:
        info["legacy_bundle"] = legacy
    meta.update(version=4, dense=info)
    info["config"] = qdrant_index.configuration(meta)
    meta["bundle_id"] = digest(meta)
    return meta


def pending_build(output):
    pending = output.with_name("." + output.name + ".pending.json")
    if pending.is_symlink():
        raise ValueError("unsafe build journal")
    if not pending.exists():
        return None
    record = json.loads(pending.read_bytes())
    if not isinstance(record, dict) or record.get("target") != str(output.resolve()):
        raise ValueError("pending build belongs to another destination")
    old = record["manifest"]
    if (not isinstance(old, dict) or old.get("version") != 4
            or old.get("bundle_id") != digest({k: v for k, v in old.items() if k != "bundle_id"})):
        raise ValueError("invalid pending build")
    return old


@contextmanager
def staging(output):
    """Serialize offline writers. A completed rename wins over its unfinished journal."""
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name("." + output.name + ".pending.json")
    fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if pending.is_symlink() or output.is_symlink():
            raise ValueError("unsafe build destination")
        if pending.exists():
            old = pending_build(output)
            if not output.exists() or _read_artifacts(output)["bundle_id"] != old["bundle_id"]:
                qdrant_index.remove_owned(old)
            pending.unlink()

        def track(meta):
            if output.exists() or output.is_symlink():
                raise ValueError("build destination exists")
            with TemporaryDirectory(dir=output.parent) as tmp:
                path = Path(tmp) / "pending.json"
                with path.open("x") as journal:
                    json.dump(dict(target=str(output.resolve()), manifest=meta), journal)
                    journal.flush()
                    os.fsync(journal.fileno())
                path.replace(pending)
                os.fsync(fd)

        yield track
        pending.unlink(missing_ok=True)
    finally:
        os.close(fd)


def store_dense(index, source, output, meta, batches, track, *, check_source=None):
    if track is None:
        with staging(output) as record:
            return store_dense(index, source, output, meta, batches, record, check_source=check_source)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dense"
        stage.mkdir()
        shutil.copyfile(source / "index.sqlite", stage / "index.sqlite")
        rows = index.db.execute("SELECT passage_id, document_id FROM chunks ORDER BY rowid")
        ids, docs = zip(*rows, strict=True)
        target = SearchIndex(index.db, meta, dense.DenseRows(ids, docs))
        qdrant_index.upload(target, batches, track)
        if check_source:
            check_source()
        return _publish(stage, output, meta)
