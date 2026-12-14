"""Immutable v2 search bundles with SQLite and optional aligned MiniLM rows."""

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

from . import dense


FTS_INTEGRITY_CHECK = "INSERT INTO blocks_fts(blocks_fts, rank) VALUES ('integrity-check', 1)"


def lexical_query(text):
    """Quote literal terms for a parameterized FTS5 MATCH query. Empty input has no hits."""
    text = unicodedata.normalize("NFC", text)
    return " OR ".join(f'"{term}"' for term in re.findall(r"[^\W_]+", text, re.UNICODE))


def write_database_rows(db, paper_rows, block_rows, corpus):
    """Populate SQLite and FTS5. Each builder checks postings before publication."""
    db.execute("PRAGMA foreign_keys=ON")
    # SQLite stores the DDL verbatim. Preserve its whitespace for reproducible bundle hashes.
    db.executescript(
        """
            CREATE TABLE papers (paper_version_id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
            CREATE TABLE blocks (
                rowid INTEGER PRIMARY KEY, block_id TEXT UNIQUE NOT NULL,
                paper_version_id TEXT NOT NULL REFERENCES papers, text TEXT NOT NULL,
                canonical TEXT NOT NULL
            );
            CREATE INDEX paper_blocks ON blocks(paper_version_id, rowid);
            CREATE TABLE corpus (manifest_sha256 TEXT NOT NULL, blocks_sha256 TEXT NOT NULL);
        """
    )
    try:
        db.execute("CREATE VIRTUAL TABLE blocks_fts USING fts5(text, content='blocks', content_rowid='rowid')")
    except sqlite3.OperationalError as error:
        raise ValueError("SQLite FTS5 is required to build the index") from error
    db.execute("INSERT INTO corpus VALUES (?, ?)", (corpus["manifest_sha256"], corpus["blocks_sha256"]))
    db.executemany("INSERT INTO papers VALUES (?, ?)", paper_rows)
    db.executemany("INSERT INTO blocks VALUES (?, ?, ?, ?, ?)", block_rows)
    db.execute("INSERT INTO blocks_fts(blocks_fts) VALUES ('rebuild')")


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


def _verify_rows(db, meta):
    documents = {key: json.loads(data) for key, data in db.execute("SELECT paper_version_id, metadata FROM papers")}
    passages = []
    source = meta["source"]
    dataset = source["dataset_id"]
    papers = _pdf_sources(source, documents) if dataset in (ingest_papers.FIXTURE, ingest_papers.PAPERS) else None
    rows = db.execute("SELECT block_id, paper_version_id, text, canonical FROM blocks ORDER BY rowid")
    for key, parent, text, data in rows:
        record = json.loads(data)
        if (parent not in documents or not isinstance(record, dict) or record.get("passage_id") != key
                or record.get("document_id") != parent or record.get("text") != text):
            raise ValueError("lexical passage differs from its indexed row")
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
        passages.append(record)
    if dataset == ingest_papers.PAPERS:
        approved = {(key, b.block_id): b.content_sha256 for key, p in papers.items()
                    for b in p.public_reuse.approved_blocks}
        if {(p["document_id"], p["passage_id"]): p["content_sha256"] for p in passages} != approved:
            raise ValueError("indexed passages differ from approved selection")
    corpus = db.execute("SELECT manifest_sha256, blocks_sha256 FROM corpus").fetchall()
    if (len(documents) != meta["document_count"] or len(passages) != meta["passage_count"]
            or digest([p["passage_id"] for p in passages]) != meta["row_map_sha256"]
            or digest([documents, passages]) != meta["records_sha256"]
            or corpus != [(digest(meta["source"]), meta["records_sha256"])]):
        raise ValueError("lexical bundle row map, records or source version mismatch")
    return tuple(p["passage_id"] for p in passages), tuple(p["document_id"] for p in passages)


def _read_artifacts(directory):
    """Check the manifest and file contents before trusting a row mapping."""
    files = list(directory.iterdir())
    names = {p.name for p in files}
    base = {"index.sqlite", "bundle.json"}
    if directory.is_symlink() or names not in (base, base | {"documents.npy"}):
        raise ValueError("expected a complete v2 lexical bundle")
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
    if (meta.get("version"), meta.get("mode"), meta.get("tokenizer")) != (2, "lexical", "unicode61"):
        raise ValueError("incompatible lexical bundle")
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
        ids, parents = _verify_rows(db, meta)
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
            rows = dense.DenseRows(matrix, ids, {key: i for i, key in enumerate(ids)}, parents)
        yield SearchIndex(db, meta, rows)


def build_lexical(output, source, documents, passages):
    """Publish only a verified, complete build. Matching retries verify the existing output."""
    output = Path(output)
    passages = sorted(passages, key=lambda p: p["passage_id"])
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
    meta = {
        "version": 2, "mode": "lexical", "tokenizer": "unicode61", "source": source,
        "document_count": len(documents), "passage_count": len(passages),
        "row_map_sha256": digest([p["passage_id"] for p in passages]),
        "records_sha256": digest([documents, passages]),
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
        doc_rows = ((key, json.dumps(documents[key], sort_keys=True)) for key in sorted(documents))
        block_rows = ((i, p["passage_id"], p["document_id"], p["text"], json.dumps(p, sort_keys=True))
                      for i, p in enumerate(passages, 1))
        corpus = {"manifest_sha256": digest(source), "blocks_sha256": meta["records_sha256"]}
        with closing(sqlite3.connect(db_path)) as db, db:
            write_database_rows(db, doc_rows, block_rows, corpus)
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
        with open_index(stage):
            pass
    stage.rename(output)
    return meta


def add_dense(source, output):
    """Extend a verified immutable lexical snapshot in a fresh sibling staging directory."""
    output = Path(output)
    with open_index(source) as index:
        if index.dense is not None:
            raise ValueError("expected a lexical-only source")

        if output.exists() or output.is_symlink():
            with open_index(output) as existing:
                base = {k: v for k, v in existing.manifest.items() if k not in ("dense", "bundle_id")}
                if existing.dense is None or digest(base) != index.manifest["bundle_id"]:
                    raise ValueError("different source or encoder at output")
                return existing.manifest

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "dense"
            stage.mkdir()
            shutil.copyfile(Path(source) / "index.sqlite", stage / "index.sqlite")
            meta = dict(index.manifest)
            del meta["bundle_id"]
            matrix = np.empty((meta["passage_count"], dense.WIDTH), dtype=np.float32)
            cursor = index.db.execute("SELECT text FROM blocks ORDER BY rowid")
            truncated = 0
            for start in range(0, len(matrix), dense.BATCH):
                texts = [row[0] for row in cursor.fetchmany(dense.BATCH)]
                batch, count = dense.encode(texts, query=False)
                matrix[start:start + len(texts)] = batch
                truncated += count
            path = stage / "documents.npy"
            np.save(path, matrix, allow_pickle=False)
            meta["dense"] = {"encoder": dense.CONTRACT, "matrix_sha256": checksum(path),
                             "records_sha256": meta["records_sha256"], "row_map_sha256": meta["row_map_sha256"],
                             "truncated_documents": truncated}
            return _publish(stage, output, meta)
