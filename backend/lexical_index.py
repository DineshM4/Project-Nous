"""Version 2 immutable SQLite bundles for lexical search."""

import errno
import hashlib
import json
import shutil
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import dense
from .indexing import FTS_INTEGRITY_CHECK, ROOT, checksum, write_database_rows


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


@dataclass
class LexicalIndex:
    db: sqlite3.Connection
    manifest: dict
    dense: "dense.DenseRows | None" = None


def _verify_rows(db, meta):
    documents = {key: json.loads(data) for key, data in db.execute("SELECT paper_version_id, metadata FROM papers")}
    passages = []
    rows = db.execute("SELECT block_id, paper_version_id, text, canonical FROM blocks ORDER BY rowid")
    for key, parent, text, data in rows:
        record = json.loads(data)
        if (parent not in documents or not isinstance(record, dict) or record.get("passage_id") != key
                or record.get("document_id") != parent or record.get("text") != text):
            raise ValueError("lexical passage differs from its indexed row")
        passages.append(record)
    corpus = db.execute("SELECT manifest_sha256, blocks_sha256 FROM corpus").fetchall()
    if (len(documents) != meta["document_count"] or len(passages) != meta["passage_count"]
            or digest([p["passage_id"] for p in passages]) != meta["row_map_sha256"]
            or digest([documents, passages]) != meta["records_sha256"]
            or corpus != [(digest(meta["source"]), meta["records_sha256"])]):
        raise ValueError("lexical bundle row map, records or source version mismatch")
    return tuple(p["passage_id"] for p in passages), tuple(p["document_id"] for p in passages)


@contextmanager
def open_lexical(directory):
    directory = Path(directory)
    names = {p.name for p in directory.iterdir()}
    base = {"index.sqlite", "bundle.json"}
    if directory.is_symlink() or names not in (base, base | {"documents.npy"}):
        raise ValueError("expected a complete v2 lexical bundle")
    path = directory / "index.sqlite"
    manifest_path = directory / "bundle.json"
    if any(p.is_symlink() or not p.is_file() for p in directory.iterdir()):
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
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        ids, parents = _verify_rows(db, meta)
        # FTS5 checks its postings against the content table via a write command.
        # Run it on a disposable copy so the published database stays immutable.
        with closing(sqlite3.connect(":memory:")) as check:
            db.backup(check)
            try:
                check.execute(FTS_INTEGRITY_CHECK)
            except sqlite3.Error as exc:
                raise ValueError("invalid lexical FTS5 index") from exc
        rows = dense.read_rows(directory / "documents.npy", meta, ids, parents) if "dense" in meta else None
        yield LexicalIndex(db, meta, rows)


def build_lexical(output, source, documents, passages):
    """Publish only a verified, complete build. Matching retries reuse the winner."""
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
        locator = passage.get("locator", {})
        match locator:
            case {"kind": "dataset_record", "record_id": owner} | {"kind": "pdf_page", "revision": owner}:
                if owner != passage["document_id"]:
                    raise ValueError("locator differs from passage parent")
            case _:
                raise ValueError("missing or unknown passage locator")
        if hashlib.sha256(passage["text"].encode()).hexdigest() != passage["content_sha256"]:
            raise ValueError(f"content hash mismatch for passage {passage['passage_id']}")
    meta = {
        "version": 2, "mode": "lexical", "tokenizer": "unicode61", "source": source,
        "document_count": len(documents), "passage_count": len(passages),
        "row_map_sha256": digest([p["passage_id"] for p in passages]),
        "records_sha256": digest([documents, passages]),
    }

    def existing():
        with open_lexical(output) as index:
            if index.dense is not None or any(index.manifest[key] != val for key, val in meta.items()):
                raise ValueError("different corpus or configuration at output; choose a new directory")
            return index.manifest

    if output.exists() or output.is_symlink():
        return existing()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "index"
        stage.mkdir()
        db_path = stage / "index.sqlite"
        doc_rows = ((key, json.dumps(documents[key], sort_keys=True)) for key in sorted(documents))
        block_rows = ((i, p["passage_id"], p["document_id"], p["text"], json.dumps(p, sort_keys=True))
                      for i, p in enumerate(passages, 1))
        write_database_rows(db_path, doc_rows, block_rows,
                            {"manifest_sha256": digest(source), "blocks_sha256": meta["records_sha256"]})
        meta["sqlite_sha256"] = checksum(db_path)
        meta["bundle_id"] = digest(meta)
        (stage / "bundle.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        with open_lexical(stage):
            pass
        try:
            stage.rename(output)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return existing()
    return meta


def build_pdf_lexical(bundle, output, *, root=ROOT, fixture_manifest=None):
    from ingestion.cli import verify_bundle

    kind = json.loads((bundle / "manifest.json").read_bytes())["kind"]
    fixture = kind == "fixture"
    if not fixture and (root / "corpus/manifest.json").read_bytes() != (ROOT / "corpus/manifest.json").read_bytes():
        raise ValueError("data root differs from the pinned release manifest")
    files = verify_bundle(bundle, root=root, manifest_path=fixture_manifest, release=not fixture)
    manifest = json.loads(files["manifest.json"])
    if manifest["kind"] != kind:
        raise ValueError("unexpected PDF manifest kind")
    source = {"dataset_id": "nous-fixture" if fixture else "nous-approved-papers",
              "transform": "canonical-pdf-block-v1", "parser": manifest["parser"],
              "input_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    documents = {p["paper_version_id"]: {"attribution": p["attribution"], "license": p["license"],
                                         "reuse": p["public_reuse"]["note"]} for p in manifest["papers"]}
    passages = []
    for line in files["blocks.jsonl"].splitlines():
        b = json.loads(line)
        passages.append({"passage_id": b["block_id"], "document_id": b["paper_version_id"],
                         "text": b["text"], "content_sha256": b["content_sha256"],
                         "locator": {**b["locator"], "source_link": b["source_link"],
                                     "source_spans": b["source_spans"], "revision": b["paper_version_id"]}})
    return build_lexical(output, source, documents, passages)


def add_dense(source, output):
    """Extend a verified immutable lexical snapshot in a fresh sibling staging directory."""
    output = Path(output)
    with open_lexical(source) as index:
        if index.dense is not None:
            raise ValueError("expected a lexical-only source")

        def reuse():
            with open_lexical(output) as existing:
                base = {k: v for k, v in existing.manifest.items() if k not in ("dense", "bundle_id")}
                if existing.dense is None or digest(base) != index.manifest["bundle_id"]:
                    raise ValueError("different source or encoder at output")
                return existing.manifest

        if output.exists() or output.is_symlink():
            return reuse()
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
            meta["bundle_id"] = digest(meta)
            (stage / "bundle.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with open_lexical(stage):
                pass
            try:
                stage.rename(output)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
                return reuse()
            return meta
