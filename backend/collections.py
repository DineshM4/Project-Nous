"""Synchronous ownership, publication and recovery for private collection builds."""

import json
import logging
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ingestion import errors, docling_parser, library as catalog
from ingestion.errors import InvalidSnapshot
from ingestion.contracts import MIGRATION_REQUIRED, digest
from ingestion.ingest_papers import AcquisitionError, DocumentTooLarge, DownloadFailed
from . import chunking, dense, indexing, qdrant_index, snapshot


VERIFICATION_FAILED = "Build verification failed. Check originals and rebuild."


class CollectionNotReady(InvalidSnapshot):
    """Membership or status does not agree with the requested snapshot."""


class EmptyCollection(ValueError):
    """There are no originals to index."""


class MigrationRequired(ValueError):
    """Legacy vectors must be migrated before use."""


class InvalidMigration(ValueError):
    """A fixed, non-sensitive migration validation failure."""


def _check_fingerprint(state, members):
    fingerprint = catalog.fingerprint(state["preset"], state["model"], state["chunk_profile"],
                                      [m["document_id"] for m in members])
    if state["fingerprint"] != fingerprint:
        raise InvalidSnapshot("collection fingerprint mismatch")


def inputs(library, key):
    state = library.collection(key)
    members = library.members(key)
    _check_fingerprint(state, members)
    for member in members:
        library.read_original(key, member["document_id"])
    return state, {m["document_id"]: m["sha256"] for m in members}


def verify_active(library, key, meta):
    state, members = inputs(library, key)
    _check_snapshot(key, state, members, meta)


def _check_snapshot(key, state, members, meta):
    source = meta["source"]
    model = meta.get("dense", {}).get("encoder", {}).get("key", "lexical")
    expected = catalog.resolve_profile(state["model"], state["preset"], previous=state)
    if (source["boundaries"].get("profile", "minilm") != expected
            or state["status"] != "ready" or state["active_digest"] != meta["bundle_id"]
            or source["dataset_id"] != "u_" + key or source["transform"] != "private-pdf-v1"
            or source["fingerprint"] != state["fingerprint"] or source["members"] != members
            or source["boundaries"]["preset"] != state["preset"] or model != state["model"]):
        raise CollectionNotReady("stale collection, rebuild required")


def chunk_settings(meta):
    """Expose effective settings, including the original MiniLM-only chunker."""
    settings = meta["source"]["boundaries"]
    return dict(profile=settings.get("profile", "minilm"), limit=settings["limit"],
                parent_limit=settings.get("parent_limit", 768), overlap=settings.get("overlap"),
                boundary_model=settings.get("boundary_model", {}).get("key"), threshold=settings.get("threshold"),
                boundary_inputs=meta["source"].get("boundary_inputs"))


def active_state(library, key):
    state = library.collection(key)
    catalog.check_writable(state)
    if state["status"] != "ready" or not state["active_digest"]:
        raise CollectionNotReady("collection is not ready")
    return state


def active_path(library, key):
    state = active_state(library, key)
    return library.build_path(key, state["active_digest"])


def _reuse(library, key, state, members, parser):
    if not state["active_digest"]:
        return {}
    directory = library.build_path(key, state["active_digest"])
    try:
        with indexing.open_index(directory) as old:
            # Only the previously active, verified snapshot may supply cached elements.
            _check_snapshot(key, state, members, old.manifest)
            if old.manifest["source"]["parser"] == parser:
                return {doc: snapshot.inspection(old.db, doc) for doc in members}
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        # A damaged snapshot must not block a replacement at the same digest.
        return None
    return {}


def diagnosis(exc):
    """Translate local failures to fixed public text. Never interpolate paths or parser output."""
    if isinstance(exc, MigrationRequired):
        return "migration_required", "Run library migrate --dry-run before importing the legacy build into Qdrant."
    if isinstance(exc, errors.RetiredEncoder):
        return "retired_encoder", MIGRATION_REQUIRED
    if isinstance(exc, InvalidMigration):
        return "migration_invalid", "Check the legacy build, ownership and pending settings before retrying."
    if isinstance(exc, errors.LibraryBusy):
        return "busy", "Stop the other library process and retry."
    if isinstance(exc, EmptyCollection):
        return "invalid_request", "Import a document before building."
    if isinstance(exc, errors.ResourceMissing):
        return "not_found", "Check the collection and document IDs with library list and library members."
    if isinstance(exc, DownloadFailed):
        return "download_failed", "Check the arXiv link and connection or import a local PDF."
    if isinstance(exc, DocumentTooLarge):
        return "too_large", "Choose a PDF up to 32 MiB."
    if isinstance(exc, AcquisitionError):
        return "invalid_document", "Check the link or choose an unencrypted text PDF with at most 100 pages."
    if isinstance(exc, (MemoryError, errors.ExtractionMemoryLimit)) or isinstance(exc.__cause__, MemoryError):
        return "memory_limit", "Free memory or use a smaller PDF, then retry."
    if isinstance(exc, errors.ExtractionTimeout):
        return "parser_timeout", "Extraction timed out. Try a smaller PDF."
    if isinstance(exc, ImportError) and exc.name in ("pypdfium2", "httpx"):
        return "intake_unavailable", "Install the intake or ingestion group before importing."
    if isinstance(exc, errors.AssetsUnavailable):
        return "assets_unavailable", "Install the ingestion group and verify pinned Docling and tokenizer files."
    if isinstance(exc, dense.EncoderUnavailable):
        return "encoder_unavailable", "Check the local-model group and pinned encoder files."
    if isinstance(exc, qdrant_index.Unavailable):
        if isinstance(exc, qdrant_index.Missing):
            return "collection_missing", "Qdrant collection missing. Restore a verified backup or rebuild."
        if isinstance(exc, qdrant_index.Stale):
            return "vector_stale", "Qdrant verification failed. Check ownership and rebuild or restore a backup."
        return "qdrant_unavailable", "Check local Qdrant and the pinned client, then retry."
    if isinstance(exc, errors.SourceChanged):
        return "source_changed", "Verify the original PDF against a backup before retrying."
    if isinstance(exc, errors.ExtractionFailed):
        return "parser_failed", "Extraction failed. Inspect the PDF and check Docling before retrying."
    if isinstance(exc, CollectionNotReady):
        return "stale_bundle", "Check the originals and rebuild the collection before searching."
    if isinstance(exc, errors.CleanupFailed):
        return "cleanup_failed", "Check membership and retry pending library cleanup."
    return "service_unavailable", "Check collection settings, originals and local dependencies, then retry."


def fail(library, key, message):
    with library.db:
        library.db.execute("UPDATE collections SET status='failed',active_digest=NULL,last_error=? WHERE id=?",
                           (message, key))


def recover(library, key):
    """Only a current source membership can return to service. This never contacts Qdrant."""
    try:
        with indexing.open_index(active_path(library, key)) as index:
            verify_active(library, key, index.manifest)
    except InvalidSnapshot:
        fail(library, key, VERIFICATION_FAILED)
    except (OSError, ValueError, sqlite3.Error, MemoryError, ImportError) as exc:
        # Registration and CLI access independently verify the build before use.
        logging.warning("Could not recheck interrupted build (%s)", type(exc).__name__)


def track(library, key, meta):
    """Journal ownership before any Qdrant writes or directory promotion."""
    bundle = meta["bundle_id"]
    path = library.build_path(key, bundle)
    if path.exists() or path.is_symlink():
        raise ValueError("unowned build destination")
    model = meta.get("dense", {}).get("encoder", {}).get("key")
    with library.db:
        if model is None:
            # A deterministic lexical retry can reclaim its own failed pre-rename record.
            deleted = library.db.execute("""DELETE FROM build_resources WHERE collection_id=? AND bundle_id=?
                AND state='cleanup' AND manifest=?""", (key, bundle, json.dumps(meta)))
            if deleted.rowcount:
                library.db.execute("DELETE FROM owned_builds WHERE collection_id=? AND bundle_id=? AND projection_model IS NULL",
                                   (key, bundle))
        library.db.execute("INSERT INTO owned_builds VALUES (?,?,?)", (key, bundle, model))
        library.db.execute("INSERT INTO build_resources VALUES (?,?,?,'staging')",
                           (key, bundle, json.dumps(meta)))


def publish(library, key, stage, meta, previous, members, desired, *, check_source=None):
    # An import preserves the existing settings, including NULL in pre-profile catalogs.
    pending = desired
    if desired is None:
        desired = {k: previous[k] for k in ("preset", "model", "chunk_profile")}
    bundle = meta["bundle_id"]
    path = library.build_path(key, bundle)
    if not path.exists() and not path.is_symlink():
        if "dense" not in meta:
            track(library, key, meta)
        stage.rename(path)
    with indexing.open_index(path) as verified:
        if verified.manifest != meta:
            raise ValueError("different build at digest path")
        if verified.dense:
            qdrant_index.verify(verified)
    if check_source:
        check_source()
    current, current_members = inputs(library, key)
    if (current["active_digest"] != previous["active_digest"] or current["fingerprint"] != previous["fingerprint"]
            or current_members != members):
        raise ValueError("inputs changed during build")
    fingerprint = meta["source"]["fingerprint"]
    _check_snapshot(key, dict(desired, active_digest=bundle, fingerprint=fingerprint, status="ready"), members, meta)
    with library.db:
        library.db.execute("BEGIN IMMEDIATE")
        if (library.collection(key) != current or {m["document_id"]: m["sha256"] for m in library.members(key)} != members
                or library.pending(key) != pending):
            raise ValueError("build superseded")
        if not library.db.execute("SELECT 1 FROM owned_builds WHERE collection_id=? AND bundle_id=?",
                                  (key, bundle)).fetchone():
            raise ValueError("unowned build destination")
        updated = library.db.execute("""UPDATE collections SET status='ready',active_digest=?,last_error=NULL,
            preset=?,model=?,chunk_profile=?,fingerprint=?
            WHERE id=? AND status='building' AND active_digest IS ? AND fingerprint=?""",
            (bundle, desired["preset"], desired["model"], desired["chunk_profile"], fingerprint,
             key, previous["active_digest"], previous["fingerprint"]))
        if updated.rowcount != 1:
            raise ValueError("build superseded")
        library.db.execute("UPDATE build_resources SET state='rollback' WHERE collection_id=? AND state='active'", (key,))
        library.db.execute("UPDATE build_resources SET state='active',manifest=? WHERE collection_id=? AND bundle_id=?",
                           (json.dumps(meta), key, bundle))
        library.db.execute("DELETE FROM pending_settings WHERE collection_id=?", (key,))
    return meta


def begin(library, key, desired):
    with library.db:
        if desired is not None:
            library.db.execute("INSERT OR REPLACE INTO pending_settings VALUES (?,?,?,?)",
                               (key, desired["preset"], desired["model"], desired["chunk_profile"]))
        library.db.execute("UPDATE collections SET status='building' WHERE id=?", (key,))


def interrupted(library, key, exc):
    with library.db:
        library.db.execute("""UPDATE build_resources SET state='cleanup'
                              WHERE collection_id=? AND state='staging'""", (key,))
        library.db.execute("""UPDATE collections SET last_error=?,
            status=CASE WHEN active_digest IS NULL THEN 'failed' ELSE 'ready' END
            WHERE id=? AND status='building'""", (diagnosis(exc)[1], key))
    if library.db.execute("SELECT 1 FROM collections WHERE id=? AND status='ready'", (key,)).fetchone():
        recover(library, key)


def build(library, key, *, preset=None, model=None, chunk_profile=None):
    """Keep current settings and digest intact until a verified publication commits."""
    previous = library.collection(key)
    desired = resolve_build(library, key, previous, preset=preset, model=model, chunk_profile=chunk_profile)
    return build_resolved(library, key, previous, desired)


def resolve_build(library, key, previous, *, preset=None, model=None, chunk_profile=None):
    catalog.check_writable(previous)
    retry = library.pending(key) if preset is model is chunk_profile is None else None
    settings = retry or previous
    preset = settings["preset"] if preset is None else preset
    model = settings["model"] if model is None else model
    profile = catalog.resolve_profile(model, preset, chunk_profile, previous=settings)
    return dict(preset=preset, model=model, chunk_profile=profile)


def build_resolved(library, key, previous, desired):
    """Apply settings resolved under the same catalog lock, after API preflight."""
    preset, model, profile = desired["preset"], desired["model"], desired["chunk_profile"]
    config = chunking.ChunkConfig(preset=preset, profile=profile)
    if not library.members(key):
        raise EmptyCollection("cannot build an empty collection")
    begin(library, key, desired)
    try:
        library.cleanup()
        state, members = inputs(library, key)
        fingerprint = catalog.fingerprint(preset, model, profile, list(members))
        parser = digest(docling_parser.parser_identity())
        cached = _reuse(library, key, previous, members, parser)
        records = []
        budget = config.budget()
        for member in library.members(key):
            doc = member["document_id"]
            inspection = (cached and cached.get(doc)) or docling_parser.inspect_document(library, key, doc)
            if any(w.startswith("partial_extraction:") for w in inspection.warnings):
                raise errors.ExtractionFailed("partial extraction, retry before indexing")
            result = chunking.chunk_document(inspection, config, budget=budget)
            metadata = dict(title=inspection.title or member["reference"], attribution=member["reference"],
                            license="Unknown", reuse="Private collection")
            records.append((inspection, result, metadata))
        # Every member uses the same validated chunk configuration.
        _, first_chunks, _ = records[0]
        source = dict(dataset_id="u_" + key, name=state["name"], transform="private-pdf-v1", members=members,
                      fingerprint=fingerprint, parser=parser, boundaries=first_chunks.boundaries)
        if cached is None or previous["status"] == "failed" and previous["last_error"] == VERIFICATION_FAILED:
            # Preserve an unreadable owned path for inspection instead of replacing it in place.
            source["recovery"] = uuid4().hex
        if preset == "semantic":
            source["boundary_inputs"] = sum(group.unit_count for _, group, _ in records)
        with TemporaryDirectory(dir=library.staging, prefix=".build-") as tmp:
            stage = Path(tmp) / "lexical"
            meta = indexing.build_rows(stage, source, snapshot.private(records))
            if model != "lexical":
                target = Path(tmp) / "dense"
                meta = indexing.add_dense(stage, target, model, track=lambda m: track(library, key, m))
                stage = target
            return publish(library, key, stage, meta, previous, members, desired)
    except BaseException as exc:
        interrupted(library, key, exc)
        raise


def cleanup(library, *, only=None):
    """Retire only explicitly detached builds. Keep the journal until both stores are clean."""
    if only is None:
        library.cleanup()
    for key, bundle, model, raw in library.retired():
        if only and (key, bundle) != only:
            continue
        meta = json.loads(raw)
        path = library.build_path(key, bundle)
        if (meta.get("bundle_id") != bundle or meta["source"]["dataset_id"] != "u_" + key
                or meta["source"]["transform"] != "private-pdf-v1" or path.is_symlink()
                or meta.get("dense", {}).get("encoder", {}).get("key") != model
                or model and meta.get("version") != 4):
            raise ValueError("ambiguous build ownership")
        if path.exists() and (path / "bundle.json").exists():
            stored = indexing._read_artifacts(path)
            if any(stored.get(k) != v for k, v in meta.items()):
                raise ValueError("unrelated build at cleanup destination")
        if path.exists() and any(p.is_symlink() or p.name not in ("bundle.json", "index.sqlite") for p in path.iterdir()):
            raise ValueError("unexpected build artifacts")
        # A partial retry may have lost its manifest. Check any surviving SQLite
        # file before deleting either half of the build.
        database = path / "index.sqlite"
        if database.exists() and indexing.checksum(database) != meta["sqlite_sha256"]:
            raise ValueError("unrelated SQLite file")
        if model:
            qdrant_index.remove_owned(meta)
        if path.exists():
            (path / "bundle.json").unlink(missing_ok=True)
            database.unlink(missing_ok=True)
            path.rmdir()
        with library.db:
            library.db.execute("DELETE FROM build_resources WHERE collection_id=? AND bundle_id=?", (key, bundle))
            library.db.execute("DELETE FROM owned_builds WHERE collection_id=? AND bundle_id=?", (key, bundle))


def retire(library):
    """Cleanup failure must not roll back already committed membership or activation."""
    try:
        cleanup(library)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, qdrant_index.Unavailable, ImportError):
        return True
    return False
