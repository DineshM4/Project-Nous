"""Per-application ownership of verified builds and their readers."""

import json
import logging
import sqlite3
from collections import Counter
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from ingestion import ingest_papers, scifact, library as catalog_db
from ingestion.errors import InvalidSnapshot
from ingestion.contracts import MIGRATION_REQUIRED, RETIRED_ENCODERS, ROOT

from . import collections, dense, qdrant_index, retrieval
from .indexing import SearchIndex, open_index

# One public alias per collection. Each dense bundle already includes the lexical index.
DEFAULT_BUNDLES = {
    "fixture": (ingest_papers.FIXTURE, ROOT / "work/demo-dense", ROOT / "work/demo-lex"),
    "papers": (ingest_papers.PAPERS, ROOT / "work/papers-dense", ROOT / "work/phase-b/papers-lex"),
    "scifact": (scifact.DATASET, ROOT / "work/scifact-dense", ROOT / "work/phase-b/scifact-lex"),
}
BUNDLE_ERRORS = (OSError, ValueError, TypeError, KeyError, sqlite3.Error, ImportError,
                 MemoryError, RuntimeError, IndexError)


def fingerprint(directory, originals=()):
    # Compare cheap file identities on requests. Full hashes and FTS checks run at startup.
    stamps = []
    for name in [*sorted(directory.iterdir()), *originals]:
        stat = name.lstat()
        stamps.append((name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(stamps)


@dataclass(frozen=True)
class RegisteredBundle:
    directory: Path
    manifest: dict
    stamps: tuple
    papers: list[dict]
    rows: dense.DenseRows | None
    encoder_ready: bool
    originals: tuple[Path, ...]
    approved_count: int | None

    def vector_problem(self):
        if "dense" not in self.manifest:
            return "unsupported_backend", "This is a lexical-only bundle."
        if self.rows is None:
            return "migration_required", "Migrate the legacy dense build to local Qdrant."
        if not self.encoder_ready:
            return "encoder_unavailable", "Check the pinned encoder files and restart."
        return None

    def capabilities(self):
        problem = self.vector_problem()
        if not problem:
            try:
                qdrant_index.verify(SearchIndex(None, self.manifest, self.rows), full=False)
            except qdrant_index.Unavailable as exc:
                problem = collections.diagnosis(exc)
        return dict(modes=("lexical",) if problem else retrieval.MODES,
                    dense_backends=[] if problem else qdrant_index.BACKENDS,
                    vector_error=problem[0] if problem and "dense" in self.manifest else None)

    def ready(self):
        try:
            return self.stamps == fingerprint(self.directory, self.originals)
        except OSError:
            return False


def register(directory, dataset=None, expect_dense=None, *, library=None, key=None):
    """Check one named snapshot before exposing its alias, at startup or after activation."""
    originals = tuple(library.original(key, m["sha256"]) for m in library.members(key)) if key else ()
    stamps = fingerprint(directory, originals)
    with open_index(directory) as index:
        source = index.manifest["source"]
        private = source.get("transform") == "private-pdf-v1"
        if private != (key is not None):
            raise ValueError("private snapshots require an active library entry")
        if private:
            collections.verify_active(library, key, index.manifest)
        elif dataset is not None:
            if source["dataset_id"] != dataset or expect_dense != ("dense" in index.manifest):
                raise ValueError("wrong dataset or index type for alias")
            if dataset == scifact.DATASET and not scifact.matches_release(source):
                raise ValueError("unexpected SciFact release")
        papers = []
        if private or source.get("transform") == "canonical-pdf-block-v1":
            rows = index.db.execute("SELECT document_id, metadata FROM documents ORDER BY document_id")
            papers = [{"id": doc, "title": json.loads(data)["title"] if private
                       else json.loads(data)["attribution"]["title"]} for doc, data in rows]
        encoder_ready = index.dense is not None and dense.available(index.manifest["dense"]["encoder"])
        if encoder_ready:
            try:
                qdrant_index.verify(index)
            except qdrant_index.Unavailable:
                logging.info("Dense search unavailable. Keeping the verified SQLite snapshot.")
        approved_count = None
        if source["dataset_id"] == ingest_papers.PAPERS:
            approved_count = index.db.execute("SELECT count(*) FROM elements").fetchone()[0]
        entry = RegisteredBundle(directory, index.manifest, stamps, papers, index.dense,
                                 encoder_ready, originals, approved_count)
        if not entry.ready():
            raise ValueError("snapshot changed during registration")
        return entry


class CollectionBusy(Exception):
    """A request still holds the build slated for replacement."""


class BundleRegistry:
    """One registry per app. The writer lock serializes library operations.
    Hold the guard only for reader accounting and swapping verified entries.
    """

    def __init__(self, bundles=None, library_root=None):
        self.paths = DEFAULT_BUNDLES if bundles is None else {
            alias: (None, path, None) for alias, path in bundles.items()
        }
        self.library_root = library_root
        self.library = None
        self.writer = Lock()
        self.retired: set[str] = set()
        self._guard = Lock()
        self._readers = Counter()
        self._verified: dict[str, RegisteredBundle] = {}

    def snapshot(self):
        with self._guard:
            return self._verified.copy()

    def get(self, alias):
        with self._guard:
            return self._verified.get(alias)

    @contextmanager
    def read(self, alias):
        with self._guard:
            entry = self._verified.get(alias)
            if entry is not None:
                self._readers[alias] += 1
        try:
            yield entry
        finally:
            if entry is not None:
                with self._guard:
                    self._readers[alias] -= 1
                    if not self._readers[alias]:
                        del self._readers[alias]

    def detach(self, alias):
        with self._guard:
            if self._readers[alias]:
                raise CollectionBusy
            return self._verified.pop(alias, None)

    def restore(self, alias, entry):
        with self._guard:
            self._verified[alias] = entry

    def activate(self, key):
        entry = register(collections.active_path(self.library, key), library=self.library, key=key)
        self.restore("u_" + key, entry)
        return entry

    def _load_builtins(self):
        for alias, (dataset, preferred, fallback) in self.paths.items():
            for directory in (preferred, fallback):
                if directory is None or not directory.exists():
                    continue
                try:
                    self._verified[alias] = register(directory, dataset, directory == preferred)
                    break
                except dense.RetiredEncoder:
                    self.retired.add(alias)
                    logging.warning("Skipping %s. %s", alias, MIGRATION_REQUIRED)
                    break
                except BUNDLE_ERRORS as exc:
                    logging.warning("Skipping %s for %s (%s)", directory.name, alias, type(exc).__name__)

    @asynccontextmanager
    async def lifespan(self, app):
        self._verified.clear()
        self.retired.clear()
        self._load_builtins()
        owner = catalog_db.catalog(self.library_root) if self.library_root else nullcontext()
        with owner as library:
            self.library = library
            try:
                for state in library.collections() if library else ():
                    if state["model"] in RETIRED_ENCODERS:
                        self.retired.add("u_" + state["id"])
                    elif state["status"] == "ready":
                        try:
                            self.activate(state["id"])
                        except dense.RetiredEncoder:
                            self.retired.add("u_" + state["id"])
                        except InvalidSnapshot:
                            collections.fail(library, state["id"], collections.VERIFICATION_FAILED)
                        except BUNDLE_ERRORS as exc:
                            # Leave the digest intact for re-verification on the next startup.
                            logging.warning("Private build unavailable at startup (%s)", type(exc).__name__)
                yield
            finally:
                self._verified.clear()
                self.retired.clear()
                self.library = None
