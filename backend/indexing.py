"""Build an immutable index directory or verify it without a provider connection."""

import argparse
import errno
import hashlib
import json
import re
import sqlite3
import sys
import unicodedata
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .embeddings import DOCUMENT, MODELS, QUERIES, QUERY, embedding_contract, normalized, offline_encoder


FTS_INTEGRITY_CHECK = "INSERT INTO blocks_fts(blocks_fts, rank) VALUES ('integrity-check', 1)"
ARTIFACTS = ("index.sqlite", "documents.npy", "queries.npy")
ROOT = Path(__file__).resolve().parents[1]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lexical_query(text):
    """Quote literal terms for a parameterized FTS5 MATCH query. Empty input has no hits."""
    text = unicodedata.normalize("NFC", text)
    return " OR ".join(f'"{term}"' for term in re.findall(r"[^\W_]+", text, re.UNICODE))


def write_database(path, papers, blocks, corpus):
    paper_rows = ((p["paper_version_id"], json.dumps(p)) for p in papers)
    block_rows = ((i, b["block_id"], b["paper_version_id"], b["text"], json.dumps(b))
                  for i, b in enumerate(blocks, 1))
    write_database_rows(path, paper_rows, block_rows, corpus)


def write_database_rows(path, paper_rows, block_rows, corpus):
    """Write the shared passage store and verify its external-content FTS5 index."""
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
            CREATE TABLE papers (paper_version_id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
            CREATE TABLE blocks (
                rowid INTEGER PRIMARY KEY, block_id TEXT UNIQUE NOT NULL,
                paper_version_id TEXT NOT NULL REFERENCES papers, text TEXT NOT NULL,
                canonical TEXT NOT NULL
            );
            CREATE INDEX paper_blocks ON blocks(paper_version_id, rowid);
            CREATE TABLE corpus (manifest_sha256 TEXT NOT NULL, blocks_sha256 TEXT NOT NULL);
        """)
        try:
            db.execute("CREATE VIRTUAL TABLE blocks_fts USING fts5(text, content='blocks', content_rowid='rowid')")
        except sqlite3.OperationalError as error:
            raise ValueError("SQLite FTS5 is required to build the index") from error
        db.execute("INSERT INTO corpus VALUES (?, ?)", (corpus["manifest_sha256"], corpus["blocks_sha256"]))
        db.executemany("INSERT INTO papers VALUES (?, ?)", paper_rows)
        db.executemany("INSERT INTO blocks VALUES (?, ?, ?, ?, ?)", block_rows)
        db.execute("INSERT INTO blocks_fts(blocks_fts) VALUES ('rebuild')")
        db.execute(FTS_INTEGRITY_CHECK)


@dataclass
class Index:
    db: sqlite3.Connection
    documents: np.ndarray
    queries: dict
    block_ids: tuple
    metadata: dict

    @cached_property
    def paper_rows(self) -> dict[str, list[int]]:
        """Vector positions in verified SQLite order, including papers with no blocks."""
        positions = {paper: [] for paper, in self.db.execute("SELECT paper_version_id FROM papers")}
        owners = self.db.execute("SELECT paper_version_id FROM blocks ORDER BY rowid")
        for position, (paper,) in enumerate(owners):
            positions[paper].append(position)
        return positions


@contextmanager
def open_index(directory, *, expected_encoder=None):
    directory = Path(directory)
    meta = json.loads((directory / "bundle.json").read_bytes())
    encoding = meta["embedding"]
    name = encoding["encoder"]
    if (meta["version"] != 1 or name not in MODELS or encoding != embedding_contract(name)
            or (expected_encoder is not None and name != expected_encoder)):
        raise ValueError("incompatible index or fixed query contract")
    if meta["sha256"] != {file: checksum(directory / file) for file in ARTIFACTS}:
        raise ValueError("index artifact checksum mismatch")
    keys = tuple(meta["block_ids"])
    with closing(sqlite3.connect((directory / "index.sqlite").resolve().as_uri() + "?mode=ro&immutable=1",
                                 uri=True)) as db:
        rows = db.execute("SELECT block_id FROM blocks ORDER BY rowid")
        if not keys or tuple(r[0] for r in rows) != keys or len(keys) != meta["block_count"]:
            raise ValueError("vector row map differs from SQLite blocks")
        corpus = db.execute("SELECT manifest_sha256, blocks_sha256 FROM corpus").fetchone()
        if corpus != (meta["manifest_sha256"], meta["blocks_sha256"]):
            raise ValueError("corpus version mismatch")
        db.execute("SELECT rowid FROM blocks_fts WHERE blocks_fts MATCH ? LIMIT 1", ('"index"',)).fetchone()
        matrices = []
        for file, count in (("documents.npy", len(keys)), ("queries.npy", len(QUERIES))):
            matrix = np.load(directory / file, allow_pickle=False, mmap_mode="r")
            if (matrix.dtype != np.float32 or matrix.shape != (count, encoding["width"])
                    or not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)):
                raise ValueError(f"incompatible or unnormalized vectors in {file}")
            matrices.append(matrix)
        queries = dict(zip(QUERIES, matrices[1], strict=True))
        hashes = {key: hashlib.sha256(row.tobytes()).hexdigest() for key, row in queries.items()}
        if hashes != meta["query_vector_sha256"]:
            raise ValueError("query vectors differ from their dimension mapping")
        yield Index(db, matrices[0], queries, keys, meta)


def build_index(blocks_path, output, encoder, *, fixture_manifest=None):
    from ingestion.cli import BundleError, verify_bundle

    if blocks_path.name != "blocks.jsonl":
        raise ValueError("supply blocks.jsonl from the Phase 1 bundle")
    folder = blocks_path.parent
    source = json.loads((folder / "manifest.json").read_bytes())
    release = source["kind"] != "fixture"
    try:
        files = verify_bundle(folder, root=ROOT, manifest_path=fixture_manifest, release=release)
    except BundleError as error:
        raise ValueError(f"Phase 1 bundle verification failed: {error}") from error
    report = json.loads(files["report.json"])

    def verify_existing():
        with open_index(output, expected_encoder=encoder) as index:
            if any(index.metadata[key] != report[key] for key in ("manifest_sha256", "blocks_sha256")):
                raise ValueError("existing output has a different corpus; choose a new directory")

    if output.exists() or output.is_symlink():
        verify_existing()
        return
    papers = json.loads(files["manifest.json"])["papers"]
    blocks = [json.loads(line) for line in files["blocks.jsonl"].splitlines()]
    width = MODELS[encoder][1]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "index"
        stage.mkdir()
        write_database(stage / "index.sqlite", papers, blocks, report)
        with offline_encoder(encoder) as encode:
            for name, texts, task in (("documents", [b["text"] for b in blocks], DOCUMENT),
                                      ("queries", list(QUERIES.values()), QUERY)):
                vectors = normalized(encode(texts, task), len(texts), width)
                np.save(stage / f"{name}.npy", vectors, allow_pickle=False)
        query_matrix = np.load(stage / "queries.npy", allow_pickle=False)
        meta = {
            "query_vector_sha256": {key: hashlib.sha256(row.tobytes()).hexdigest()
                                    for key, row in zip(QUERIES, query_matrix, strict=True)},
            "version": 1, "embedding": embedding_contract(encoder),
            "manifest_sha256": report["manifest_sha256"], "blocks_sha256": report["blocks_sha256"],
            "block_count": len(blocks), "block_ids": [b["block_id"] for b in blocks],
            "sha256": {name: checksum(stage / name) for name in ARTIFACTS},
        }
        (stage / "bundle.json").write_text(json.dumps(meta, indent=2) + "\n")
        with open_index(stage, expected_encoder=encoder):
            pass
        try:
            stage.rename(output)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            verify_existing()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--blocks", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--embedding", choices=MODELS, required=True)
    build.add_argument("--fixture-manifest", type=Path, help="pinned source manifest for a synthetic fixture build")
    lexical = commands.add_parser("build-lexical", help="adapt a verified PDF bundle for arbitrary lexical search")
    lexical.add_argument("--source", type=Path, required=True)
    lexical.add_argument("--out", type=Path, required=True)
    lexical.add_argument("--data-root", type=Path, default=ROOT, help="checkout with pinned PDFs and manifest")
    lexical.add_argument("--fixture-manifest", type=Path)
    extend = commands.add_parser("add-dense")
    extend.add_argument("--from-bundle", type=Path, required=True)
    extend.add_argument("--encoder", choices=["minilm"], required=True)
    extend.add_argument("--out", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--bundle", type=Path, required=True)
    verify.add_argument("--embedding", choices=MODELS)
    args = parser.parse_args()
    if args.command == "add-dense":
        from .dense import EncoderUnavailable
        from .lexical_index import add_dense

        try:
            print(json.dumps(add_dense(args.from_bundle, args.out), indent=2))
        except EncoderUnavailable as exc:
            parser.exit(1, f"{exc}: {exc.__cause__}\n")
        return
    if args.command == "build-lexical":
        from ingestion.cli import BundleError
        from .lexical_index import build_pdf_lexical

        try:
            meta = build_pdf_lexical(args.source, args.out, root=args.data_root, fixture_manifest=args.fixture_manifest)
        except BundleError as exc:
            raise ValueError(f"PDF source verification failed: {exc}") from exc
        print(json.dumps(meta, indent=2))
        return
    if args.command == "verify" and json.loads((args.bundle / "bundle.json").read_bytes())["version"] == 2:
        from .lexical_index import open_lexical

        if args.embedding is not None:
            raise ValueError("--embedding applies to v1 indexes only")
        with open_lexical(args.bundle) as index:
            print(f"Verified v2 bundle {index.manifest['bundle_id']}, {index.manifest['passage_count']} passages")
        return
    if args.command == "build":
        build_index(args.blocks, args.out, args.embedding, fixture_manifest=args.fixture_manifest)
        directory = args.out
    else:
        directory = args.bundle
    with open_index(directory, expected_encoder=args.embedding) as index:
        print(f"Verified {directory}: {index.metadata['embedding']['model']}, "
              f"{len(index.block_ids)} blocks, {len(index.queries)} fixed queries")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as error:
        sys.exit(f"Index error: {error}")
