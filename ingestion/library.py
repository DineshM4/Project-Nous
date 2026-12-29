"""Private, single-owner catalog. Searchable snapshots are built separately."""

import fcntl
import os
import re
import sqlite3
import shutil
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import get_args
from uuid import uuid4

from .contracts import ROOT, CollectionModel, MIGRATION_REQUIRED, RETIRED_ENCODERS, PdfPin, Preset, digest
from . import errors
from .ingest_papers import MAX_PDF_BYTES


DEFAULT_ROOT = ROOT / "work/library"
DEFAULT_MODEL = "minilm"


def check_writable(state):
    if state["model"] in RETIRED_ENCODERS:
        raise errors.RetiredEncoder(MIGRATION_REQUIRED)


def resolve_profile(model, preset, profile=None, *, previous=None):
    """Keep existing boundaries on rebuild. New structural builds share short chunks."""
    if model not in get_args(CollectionModel) or preset not in get_args(Preset):
        raise errors.InvalidProfile("invalid collection settings")
    native = "minilm" if model == "lexical" else model
    if profile is None:
        if previous and (model, preset) == (previous["model"], previous["preset"]):
            # A pre-profile catalog used native boundaries, including for BGE-base.
            profile = previous["chunk_profile"] or native
        else:
            return "minilm" if preset == "structure" else native
    if profile != native and not (preset == "structure" and profile == "minilm"):
        raise errors.InvalidProfile("incompatible chunk profile")
    return profile


def fingerprint(preset, model, profile, ids):
    if profile is None:
        return digest([preset, model, ids])  # original catalog identity, checked against its own manifest
    from backend import chunking, dense

    cfg = chunking.ChunkConfig(preset=preset, profile=resolve_profile(model, preset, profile))
    return digest([preset, model, dense.PROFILES.get(model), cfg.model_dump(), dense.PROFILES[profile], ids])


def directory(path: Path) -> Path:
    if path.is_symlink():
        raise ValueError("library directories cannot be symlinks")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


@contextmanager
def catalog(root: Path = DEFAULT_ROOT):
    """Hold one local owner across intake and cleanup, without a long SQL transaction."""
    directory(root)
    path = root / "library.sqlite"
    # A flock on the SQLite file itself conflicts with SQLite's locks on macOS.
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
    with os.fdopen(os.open(root / ".owner", flags, 0o600), "rb+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise errors.LibraryBusy("library is busy") from error
        os.close(os.open(path, flags, 0o600))
        db = sqlite3.connect(path, check_same_thread=False)
        try:
            db.row_factory = sqlite3.Row
            db.executescript("""
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS collections (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL,
                    preset TEXT NOT NULL, model TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('empty','dirty','building','failed','ready')),
                    active_digest TEXT, last_error TEXT, chunk_profile TEXT
                ) STRICT;
                CREATE TABLE IF NOT EXISTS members (
                    collection_id TEXT REFERENCES collections(id) ON DELETE CASCADE,
                    document_id TEXT, sha256 TEXT NOT NULL,
                    source_kind TEXT NOT NULL, reference TEXT NOT NULL,
                    resolved_url TEXT, revision TEXT, acquired_at TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL, page_count INTEGER NOT NULL,
                    PRIMARY KEY(collection_id, document_id), UNIQUE(collection_id, sha256)
                ) STRICT;
                CREATE TABLE IF NOT EXISTS owned_builds (
                    collection_id TEXT, bundle_id TEXT, projection_model TEXT,
                    PRIMARY KEY(collection_id, bundle_id)
                ) STRICT;
                CREATE TABLE IF NOT EXISTS pending_settings (
                    collection_id TEXT PRIMARY KEY REFERENCES collections(id) ON DELETE CASCADE,
                    preset TEXT NOT NULL, model TEXT NOT NULL, chunk_profile TEXT NOT NULL
                ) STRICT;
                CREATE TABLE IF NOT EXISTS build_resources (
                    collection_id TEXT, bundle_id TEXT, manifest TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('staging','active','rollback','cleanup')),
                    PRIMARY KEY(collection_id, bundle_id)
                ) STRICT;
                CREATE TABLE IF NOT EXISTS pending_cleanup (
                    collection_id TEXT, sha256 TEXT, PRIMARY KEY(collection_id, sha256)
                ) STRICT;
            """)
            if "chunk_profile" not in {r["name"] for r in db.execute("PRAGMA table_info(collections)")}:
                with db:
                    db.execute("ALTER TABLE collections ADD COLUMN chunk_profile TEXT")
            recovering = [row[0] for row in db.execute(
                "SELECT id FROM collections WHERE status='building' AND active_digest IS NOT NULL AND model NOT IN (?,?)",
                RETIRED_ENCODERS)]
            with db:
                # A commit updates both tables atomically. Uncommitted uploads remain retryable cleanup.
                db.execute("UPDATE build_resources SET state='cleanup' WHERE state='staging'")
                db.execute("""UPDATE collections SET status=CASE WHEN active_digest IS NULL THEN 'failed' ELSE 'ready' END,
                              last_error='Interrupted build. Retry.'
                              WHERE status='building' AND model NOT IN (?,?)""", RETIRED_ENCODERS)
            # A killed writer may have missed its temporary file's context manager.
            staging = directory(root / ".staging")
            for leftover in staging.glob(".intake-*.part"):
                leftover.unlink()
            for leftover in staging.glob(".build-*"):
                if leftover.is_dir() and not leftover.is_symlink() and not any(leftover.rglob("documents.npy")):
                    shutil.rmtree(leftover)
            library = Library(root, db)
            if recovering:
                from backend.collections import recover

                for key in recovering:
                    recover(library, key)
            yield library
        finally:
            db.close()


class Library:
    def __init__(self, root: Path, db: sqlite3.Connection, *, readonly=False):
        self.readonly = readonly
        self.root = root
        self.staging = root / ".staging"
        self.db = db

    def collections(self):
        return [dict(row) for row in self.db.execute("""
            SELECT c.*, count(m.document_id) AS member_count FROM collections c
            LEFT JOIN members m ON m.collection_id=c.id GROUP BY c.id ORDER BY c.name,c.id
        """)]

    def collection(self, collection_id):
        row = self.db.execute("SELECT * FROM collections WHERE id=?", (collection_id,)).fetchone()
        if row is None:
            raise errors.ResourceMissing("unknown private collection")
        # Read-only inspection of a pre-profile catalog cannot add the missing column.
        state = dict(row)
        state.setdefault("chunk_profile", None)
        return state

    def create(self, name: str, preset="structure", model=DEFAULT_MODEL, chunk_profile=None):
        name = name.strip()
        if not name or len(name) > 120 or not name.isprintable():
            raise ValueError("invalid collection name")
        profile = resolve_profile(model, preset, chunk_profile)
        key = uuid4().hex
        with self.db:
            self.db.execute("""INSERT INTO collections (id,name,preset,model,chunk_profile,fingerprint,status)
                             VALUES (?,?,?,?,?,?,'empty')""",
                            (key, name, preset, model, profile, fingerprint(preset, model, profile, [])))
        return self.collection(key)

    def members(self, key):
        self.collection(key)
        return [dict(row) for row in self.db.execute(
            "SELECT * FROM members WHERE collection_id=? ORDER BY document_id", (key,))]

    def member(self, key, document_id):
        row = self.db.execute("SELECT * FROM members WHERE collection_id=? AND document_id=?",
                              (key, document_id)).fetchone()
        if row is None:
            raise errors.ResourceMissing("unknown private document")
        return dict(row)

    def _folder(self, name, key):
        parent = self.root / name
        if self.readonly:
            if parent.is_symlink() or (parent / key).is_symlink() or not (parent / key).is_dir():
                raise ValueError("invalid private directory")
            return parent / key
        return directory(directory(parent) / key)

    def original(self, key: str, sha256: str) -> Path:
        if not re.fullmatch("[0-9a-f]{32}", key) or not re.fullmatch("[0-9a-f]{64}", sha256):
            raise ValueError("invalid original identifier")
        parent = self._folder("originals", key)
        return parent / f"{sha256}.pdf"

    def pending(self, key):
        if self.readonly and not self.db.execute("SELECT 1 FROM sqlite_master WHERE name='pending_settings'").fetchone():
            return None
        row = self.db.execute("SELECT preset,model,chunk_profile FROM pending_settings WHERE collection_id=?",
                              (key,)).fetchone()
        return dict(row) if row else None

    def _detach(self, key):
        # A membership edit invalidates every managed snapshot of these sources.
        # Old catalogs have no build_resources entry. Never infer permission to delete them.
        self.db.execute("DELETE FROM pending_settings WHERE collection_id=?", (key,))
        self.db.execute("UPDATE build_resources SET state='cleanup' WHERE collection_id=? AND state!='rollback'", (key,))

    def _invalidate(self, key):
        self._detach(key)
        config = self.collection(key)
        ids = [row["document_id"] for row in self.members(key)]
        value = fingerprint(config["preset"], config["model"], config["chunk_profile"], ids)
        self.db.execute("""UPDATE collections SET fingerprint=?, status=?, active_digest=NULL,
                           last_error=NULL WHERE id=?""", (value, "dirty" if ids else "empty", key))

    def build_path(self, key, bundle):
        if not re.fullmatch("[0-9a-f]{32}", key) or not re.fullmatch("[0-9a-f]{64}", bundle):
            raise ValueError("invalid private build identity")
        return self._folder("builds", key) / bundle

    def remove(self, key, document_id=None):
        check_writable(self.collection(key))
        targets = self.members(key) if document_id is None else [self.member(key, document_id)]
        with self.db:
            self.db.executemany("INSERT INTO pending_cleanup VALUES (?,?)",
                                [(key, row["sha256"]) for row in targets])
            if document_id is None:
                self._detach(key)
                self.db.execute("DELETE FROM collections WHERE id=?", (key,))
            else:
                self.db.execute("DELETE FROM members WHERE collection_id=? AND document_id=?", (key, document_id))
                self._invalidate(key)
        self.cleanup()

    def retired(self):
        return self.db.execute("""
            SELECT b.*,r.manifest FROM owned_builds b JOIN build_resources r USING(collection_id,bundle_id)
            LEFT JOIN collections c ON b.collection_id=c.id
            WHERE r.state='cleanup' AND (c.id IS NULL OR (b.bundle_id IS NOT c.active_digest AND c.model NOT IN (?,?)))
              AND (b.projection_model IS NULL OR b.projection_model NOT IN (?,?))
        """, RETIRED_ENCODERS * 2).fetchall()

    def cleanup(self):
        for key, sha in self.db.execute("SELECT * FROM pending_cleanup").fetchall():
            try:
                self.original(key, sha).unlink(missing_ok=True)
            except (OSError, ValueError) as error:
                raise errors.CleanupFailed("removed from catalog, original cleanup pending, retry cleanup") from error
            with self.db:
                self.db.execute("DELETE FROM pending_cleanup WHERE collection_id=? AND sha256=?", (key, sha))

    def read_original(self, key, document_id) -> bytes:
        """Read through a single descriptor and return only the verified bytes."""
        row = self.member(key, document_id)
        if digest([row["source_kind"], row["sha256"]]) != document_id:
            raise errors.SourceChanged("stored document identity mismatch")
        path = self.original(key, row["sha256"])
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as source:
            data = source.read(MAX_PDF_BYTES + 1)
        if len(data) != row["size_bytes"] or sha256(data).hexdigest() != row["sha256"]:
            raise errors.SourceChanged("stored original checksum mismatch")
        return data

    def add(self, key, temporary: Path, pin: PdfPin, reference, resolved_url=None, revision=None):
        """Commit only validated originals. A pending row covers a crash during promotion."""
        check_writable(self.collection(key))
        existing = self.db.execute("SELECT * FROM members WHERE collection_id=? AND sha256=?",
                                   (key, pin.sha256)).fetchone()
        if existing:
            self.read_original(key, existing["document_id"])
            return {"member": dict(existing), "duplicate": True}

        kind = "arxiv" if resolved_url else "upload"
        document_id = digest([kind, pin.sha256])
        path = self.original(key, pin.sha256)
        self.cleanup()
        if path.is_symlink() or path.exists():
            raise ValueError("unexpected file at original destination")
        with self.db:
            self.db.execute("INSERT INTO pending_cleanup VALUES (?,?)", (key, pin.sha256))
        try:
            os.link(temporary, path)
            with self.db:
                self.db.execute("INSERT INTO members VALUES (?,?,?,?,?,?,?,?,?,?)",
                                (key, document_id, pin.sha256, kind, reference, resolved_url, revision,
                                 pin.acquired_at.isoformat(), pin.size_bytes, pin.page_count))
                self._invalidate(key)
                self.db.execute("DELETE FROM pending_cleanup WHERE collection_id=? AND sha256=?",
                                (key, pin.sha256))
        except BaseException:
            self.cleanup()
            raise
        return {"member": self.member(key, document_id), "duplicate": False}
