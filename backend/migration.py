"""Offline v3 importer. This is the only application module that reads legacy vector files."""

import fcntl
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ingestion import ingest_papers, library as catalog, scifact
from ingestion.contracts import checksum, digest

from . import collections, dense, indexing, qdrant_index as qdrant


@contextmanager
def inspect_catalog(root):
    """No DDL, startup reconciliation, staging cleanup or creation of missing paths."""
    path = root / "library.sqlite"
    if (root.is_symlink() or path.is_symlink() or not path.is_file()
            or any(root.glob("library.sqlite-*"))):
        raise ValueError("stop writers and check the offline catalog")
    with os.fdopen(os.open(root / ".owner", os.O_RDONLY | os.O_NOFOLLOW), "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.row_factory = sqlite3.Row
            yield catalog.Library(root, db, readonly=True)


def _legacy(directory, index):
    meta = index.manifest
    if meta["version"] != 3 or "dense" not in meta:
        raise collections.InvalidMigration("expected a v3 dense source, lexical builds need no migration")
    info = meta["dense"]
    spec = dense.profile(info["encoder"])
    if (type(info.get("truncated_documents")) is not int or info["truncated_documents"] != 0
            or any(info[k] != meta[k] for k in ("records_sha256", "row_map_sha256", "chunks_sha256"))
            or not re.fullmatch("[a-f0-9]{64}", info["base"])):
        raise collections.InvalidMigration("incompatible legacy manifest or row map")
    source = meta["source"]
    if source["dataset_id"] == scifact.DATASET and not scifact.matches_release(source):
        raise ValueError("unexpected SciFact release")
    if windows := info.get("native_windows"):
        from .token_windows import TokenBudget

        if not any(windows["tokenizer"] == TokenBudget.for_model(key).identity
                   for key in dict.fromkeys(("minilm", spec["key"]))):
            raise collections.InvalidMigration("incompatible legacy tokenizer")
    elif info["base"] != digest({k: v for k, v in meta.items() if k not in ("bundle_id", "dense")}):
        # Without rechunking the source is the same lexical SQLite snapshot.
        raise collections.InvalidMigration("incompatible legacy manifest or row map")
    path = directory / "documents.npy"
    if checksum(path) != info["matrix_sha256"]:
        raise collections.InvalidMigration("legacy matrix checksum mismatch")
    try:
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    except EOFError as exc:
        raise ValueError("incomplete legacy matrix") from exc
    if not isinstance(matrix, np.memmap) or matrix.shape != (meta["passage_count"], spec["width"]):
        raise collections.InvalidMigration("legacy vector shape mismatch")
    for batch in _batches(matrix):
        dense.check_vectors(batch, len(batch), spec["width"])
    ids = index.db.execute("SELECT passage_id FROM chunks ORDER BY rowid")
    rows = digest([(key, sha256(row).hexdigest()) for (key,), row in zip(ids, matrix, strict=True)])
    alignment = rows if spec == dense.MINILM else digest([spec, rows])
    if alignment != info["alignment_sha256"]:
        raise collections.InvalidMigration("legacy vector row alignment mismatch")
    return matrix


def _batches(matrix):
    for i in range(0, len(matrix), qdrant.BATCH):
        yield matrix[i:i + qdrant.BATCH]


def _unchanged(path, meta):
    if indexing._read_artifacts(path) != meta or checksum(path / "documents.npy") != meta["dense"]["matrix_sha256"]:
        raise collections.InvalidMigration("legacy source changed during import")


def _owned(library, key, bundle):
    if not library.db.execute("SELECT 1 FROM owned_builds WHERE collection_id=? AND bundle_id=?", (key, bundle)).fetchone():
        raise collections.InvalidMigration("unowned private build")
    return library.build_path(key, bundle)


def _rollback_source(library, key, state, meta):
    previous = meta.get("dense", {}).get("legacy_bundle")
    if not previous or meta["version"] != 4:
        raise collections.InvalidMigration("expected an active imported build")
    source = _owned(library, key, previous)
    if not source.is_dir() or not (source / "documents.npy").is_file():
        raise collections.InvalidMigration("legacy rollback source unavailable")
    with indexing.open_index(source) as legacy:
        matrix = _legacy(source, legacy)
        _, members = collections.inputs(library, key)
        collections._check_snapshot(key, dict(state, active_digest=previous), members, legacy.manifest)
        if legacy.manifest["sqlite_sha256"] != meta["sqlite_sha256"]:
            raise collections.InvalidMigration("rollback SQLite mismatch")
    return source, matrix, members, legacy.manifest


def _report(source, target, meta, status, active):
    info = meta["dense"]
    return dict(status=status, source=str(source), rollback=str(source), target=str(target),
                source_digest=info["legacy_bundle"], active_digest=active, bundle_id=meta["bundle_id"],
                owner=qdrant.ownership(meta), collection=qdrant.collection(meta), points=meta["passage_count"],
                encoder=info["encoder"]["key"], dimension=info["encoder"]["width"],
                vector_bytes=meta["passage_count"] * info["encoder"]["width"] * 4)


def migrate(source, target, *, dry_run, library=None, key=None):
    """Resume by verifying a finished target or restarting just its journaled, incomplete upload."""
    if library:
        state = collections.active_state(library, key)
        if library.pending(key):
            raise collections.InvalidMigration("resolve the pending build before migration or rollback")
        source = _owned(library, key, state["active_digest"])
    with indexing.open_index(source) as index:
        old = index.manifest
        if library:
            collections.verify_active(library, key, old)
            if old["version"] == 4 and "legacy_bundle" in old["dense"]:
                original, matrix, _, legacy = _rollback_source(library, key, state, old)
                qdrant.verify(index, reference=matrix)
                _unchanged(original, legacy)
                return _report(original, source, old, "verified", old["bundle_id"])
            target = source.parent
        elif (old["source"]["dataset_id"] not in (ingest_papers.FIXTURE, ingest_papers.FULL_PAPERS, scifact.DATASET)
              or old["source"].get("transform") == "private-pdf-v1" or target.is_symlink()
              or source.resolve() in target.resolve().parents or target.resolve() == source.resolve()):
            raise ValueError("use a known built-in source and a distinct output, or use library migrate")
        matrix = _legacy(source, index)
        info = old["dense"]
        attempt = digest([old["bundle_id"], str(target.resolve())])[:32]
        meta = indexing.dense_manifest(old, info["encoder"], info["base"], info.get("native_windows"),
                                       attempt=attempt, legacy=old["bundle_id"])
        if library:
            target = library.build_path(key, meta["bundle_id"])
        if target.is_symlink():
            raise ValueError("unsafe migration target")
        pending = False
        if library:
            if library.db.execute("SELECT 1 FROM sqlite_master WHERE name='build_resources'").fetchone():
                resource = library.db.execute("SELECT state FROM build_resources WHERE collection_id=? AND bundle_id=?",
                                              (key, meta["bundle_id"])).fetchone()
                pending = resource is not None and resource[0] in ("cleanup", "staging")
        else:
            journal = indexing.pending_build(target)
            if journal is not None and journal != meta:
                raise ValueError("another build is pending at this destination")
            pending = journal is not None and not target.exists()

        exists = target.exists() and not pending
        if exists:
            if library:
                _owned(library, key, meta["bundle_id"])
            with indexing.open_index(target) as existing:
                if existing.manifest["bundle_id"] != meta["bundle_id"]:
                    raise ValueError("different build at migration target")
                qdrant.verify(existing, reference=matrix)
                meta = existing.manifest
        else:
            with qdrant._service() as service:
                if service.info().version != qdrant.CONFIG["server"]:
                    raise qdrant.Stale("wrong Qdrant server version")
                name = qdrant.collection(meta)
                if service.collection_exists(name) and (
                        not pending or service.get_collection(name).config.metadata != qdrant.ownership(meta)):
                    raise qdrant.Stale("refusing ambiguous migration target")
        if exists and (dry_run or not library):
            _unchanged(source, old)
        if dry_run:
            return _report(source, target, meta, "verified" if exists else "resume" if pending else "ready",
                           old["bundle_id"])
        def check_source():
            _unchanged(source, old)

        batches = _batches(matrix)
        if library:
            if pending:
                collections.cleanup(library, only=(key, meta["bundle_id"]))
            collections.begin(library, key, None)
            try:
                with TemporaryDirectory(dir=library.staging, prefix=".build-") as tmp:
                    stage = Path(tmp) / "converted"
                    if not exists:
                        indexing.store_dense(index, source, stage, meta, batches, lambda m: collections.track(library, key, m))
                    collections.publish(library, key, stage, meta, state, old["source"]["members"], None,
                                        check_source=check_source)
            except BaseException as exc:
                collections.interrupted(library, key, exc)
                raise
        elif not exists:
            target.parent.mkdir(parents=True, exist_ok=True)
            indexing.store_dense(index, source, target, meta, batches, None, check_source=check_source)
        else:
            with indexing.staging(target):
                pass
        return _report(source, target, meta, "verified" if exists else "imported",
                       meta["bundle_id"] if library else old["bundle_id"])


def rollback(library, key):
    """Offline only. Return an imported private build to the corresponding protected v3 digest."""
    state = library.collection(key)
    if library.pending(key):
        raise collections.InvalidMigration("resolve the pending build before migration or rollback")
    current = collections.active_path(library, key)
    _owned(library, key, state["active_digest"])
    with indexing.open_index(current) as index:
        collections.verify_active(library, key, index.manifest)
        original, _, members, _ = _rollback_source(library, key, state, index.manifest)
        previous = original.name
    with library.db:
        library.db.execute("BEGIN IMMEDIATE")
        if library.collection(key) != state or {m["document_id"]: m["sha256"] for m in library.members(key)} != members:
            raise ValueError("rollback superseded")
        library.db.execute("UPDATE build_resources SET state='rollback' WHERE collection_id=? AND bundle_id=?",
                           (key, state["active_digest"]))
        library.db.execute("UPDATE collections SET active_digest=?,last_error=NULL WHERE id=?", (previous, key))
    return {"status": "restored v3, use the compatible code", "active_digest": previous}
