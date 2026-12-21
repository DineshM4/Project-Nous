"""Immutable v3 search bundles with verified source extents and optional dense rows."""

import hashlib
import json
import re
import shutil
import sqlite3
import unicodedata
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ingestion import ingest_papers, scifact
from ingestion.contracts import MAX_BLOCK_UTF8_BYTES, PaperLocation, RecordLocation, checksum, digest

from . import dense, snapshot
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
    papers = _pdf_sources(source, documents) if dataset in (ingest_papers.FIXTURE, ingest_papers.PAPERS) else None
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
    if dataset == ingest_papers.PAPERS:
        approved = {(key, b.block_id): b.content_sha256 for key, p in papers.items()
                    for b in p.public_reuse.approved_blocks}
        if {(p["document_id"], p["passage_id"]): p["content_sha256"] for p in passages} != approved:
            raise ValueError("indexed passages differ from approved selection")


def _verify_rows(db, meta):
    rows = snapshot.read_rows(db)
    if db.execute("PRAGMA foreign_key_check").fetchone() or digest(rows) != meta["chunks_sha256"]:
        raise ValueError("snapshot foreign key or logical checksum mismatch")
    documents, originals = snapshot.verify(rows, meta["source"], meta.get("dense", {}).get("native_windows"))
    if originals:
        _check_native(meta["source"], documents, originals)
        originals.sort(key=lambda p: p["passage_id"])
        if digest([documents, originals]) != meta["records_sha256"]:
            raise ValueError("source record checksum mismatch")
    elif meta["records_sha256"] != meta["chunks_sha256"]:
        raise ValueError("private source checksum mismatch")
    ids = tuple(row[1] for row in rows["chunks"])
    if (len(documents) != meta["document_count"] or len(ids) != meta["passage_count"]
            or ids != tuple(sorted(ids)) or not ids or digest(ids) != meta["row_map_sha256"]):
        raise ValueError("lexical bundle row map or source version mismatch")
    return ids, tuple(row[2] for row in rows["chunks"])


def _read_artifacts(directory):
    """Check the manifest and file contents before trusting a row mapping."""
    files = list(directory.iterdir())
    names = {p.name for p in files}
    base = {"index.sqlite", "bundle.json"}
    if directory.is_symlink() or names not in (base, base | {"documents.npy"}):
        raise ValueError("expected a complete v3 lexical bundle")
    path = directory / "index.sqlite"
    manifest_path = directory / "bundle.json"
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("bundle artifacts must be regular files")
    meta = json.loads(manifest_path.read_bytes())
    if not isinstance(meta, dict) or not isinstance(meta.get("source"), dict):
        raise ValueError("invalid lexical bundle manifest")
    if ("dense" in meta) != ("documents.npy" in names):
        raise ValueError("incomplete dense bundle")
    dataset = meta["source"].get("dataset_id")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("missing dataset ID")
    if (meta.get("version"), meta.get("mode"), meta.get("tokenizer")) != (3, "lexical", "unicode61"):
        raise ValueError("incompatible bundle, rebuild into a fresh directory with schema v3")
    identity = {k: v for k, v in meta.items() if k != "bundle_id"}
    if meta.get("bundle_id") != digest(identity) or checksum(path) != meta.get("sqlite_sha256"):
        raise ValueError("lexical bundle checksum mismatch")
    matrix = dense.read_matrix(directory / "documents.npy", meta) if "dense" in meta else None
    return meta, matrix


def read_database(directory):
    uri = (directory / "index.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    return closing(sqlite3.connect(uri, uri=True))


@contextmanager
def open_index(directory):
    directory = Path(directory)
    meta, matrix = _read_artifacts(directory)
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
        rows = None
        if matrix is not None:
            if dense.alignment(ids, matrix, meta["dense"]["encoder"]) != meta["dense"]["alignment_sha256"]:
                raise ValueError("vector row alignment mismatch")
            rows = dense.DenseRows(matrix, ids, {key: i for i, key in enumerate(ids)}, document_ids)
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
            if index.dense is not None or any(index.manifest[key] != val for key, val in meta.items()):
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
    meta["bundle_id"] = digest(meta)
    (stage / "bundle.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if "dense" in meta:
        # add_dense inherited the verified source's SQLite checksum and row map.
        # Check the copy and new matrix without scanning the same rows and postings twice.
        stored, _ = _read_artifacts(stage)
        if stored != meta:
            raise ValueError("staged dense manifest changed")
        dataset = meta["source"]["dataset_id"]
        if dataset in (ingest_papers.PAPERS, ingest_papers.FIXTURE):
            # Permissions may have changed during encoding. The SQLite rows were verified on entry.
            manifest = ingest_papers.pdf_manifest(dataset)
            if ingest_papers.pdf_metadata(dataset, manifest)[0] != meta["source"]:
                raise ValueError("pinned PDF manifest changed during encoding")
    else:
        with open_index(stage) as checked:
            stored = checked.manifest
    stage.rename(output)
    return stored


def add_dense(source, output, model="minilm", *, window_profile=None):
    """Derive bounded native children when necessary. Preserve whole-record lexical controls."""
    from .token_windows import TokenBudget

    if model not in dense.PROFILES:
        raise ValueError("Unsupported encoder. Build a fresh index with minilm or bge-base.")
    if window_profile not in (None, "minilm", model):
        raise ValueError("incompatible window profile")
    spec = dense.PROFILES[model]
    output = Path(output)
    with open_index(source) as index:
        if index.dense is not None:
            raise ValueError("expected a lexical-only source")
        dataset = index.manifest["source"]["dataset_id"]
        windows = None
        if dataset in (ingest_papers.PAPERS, scifact.DATASET):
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
                return existing.manifest
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            base = Path(tmp) / "bounded"
            if windows:
                documents, passages = snapshot.verify(snapshot.read_rows(index.db), index.manifest["source"])
                rows = snapshot.native(documents, passages, budget)
                build_rows(base, index.manifest["source"], rows, index.manifest["records_sha256"])
                with open_index(base) as bounded:
                    return _encode(bounded, base, output, spec, index.manifest["bundle_id"], windows)
            return _encode(index, Path(source), output, spec, index.manifest["bundle_id"])


def _encode(index, source, output, spec, base, windows=None):
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dense"
        stage.mkdir()
        shutil.copyfile(source / "index.sqlite", stage / "index.sqlite")
        meta = dict(index.manifest)
        del meta["bundle_id"]
        matrix = np.empty((meta["passage_count"], spec["width"]), dtype=np.float32)
        cursor = index.db.execute("SELECT passage_id,text FROM chunks ORDER BY rowid")
        ids = []
        for start in range(0, len(matrix), spec["batch_size"]):
            keys, texts = zip(*cursor.fetchmany(spec["batch_size"]), strict=True)
            ids.extend(keys)
            batch, count = dense.encode(list(texts), query=False, contract=spec)
            if count:
                raise ValueError("truncated documents are prohibited")
            dense.check_vectors(batch, len(keys), spec["width"])
            matrix[start:start + len(keys)] = batch
        path = stage / "documents.npy"
        np.save(path, matrix, allow_pickle=False)
        meta["dense"] = {"encoder": spec, "matrix_sha256": checksum(path), "base": base,
                         "records_sha256": meta["records_sha256"], "row_map_sha256": meta["row_map_sha256"],
                         "chunks_sha256": meta["chunks_sha256"], "alignment_sha256": dense.alignment(ids, matrix, spec),
                         "truncated_documents": 0}
        if windows:
            meta["dense"]["native_windows"] = windows
        return _publish(stage, output, meta)
