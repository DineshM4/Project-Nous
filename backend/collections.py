"""Synchronous ownership, publication and recovery for private collection builds."""

import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from ingestion import docling_parser, library as catalog
from ingestion.contracts import MIGRATION_REQUIRED, digest
from ingestion.ingest_papers import AcquisitionError
from . import chunking, dense, indexing, qdrant_index, snapshot


def _check_fingerprint(state, members):
    fingerprint = catalog.fingerprint(state["preset"], state["model"], state["chunk_profile"],
                                      [m["document_id"] for m in members])
    if state["fingerprint"] != fingerprint:
        raise ValueError("collection fingerprint mismatch")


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
        raise ValueError("stale collection, rebuild required")


def chunk_settings(meta):
    """Expose effective settings, including the original MiniLM-only chunker."""
    settings = meta["source"]["boundaries"]
    return dict(profile=settings.get("profile", "minilm"), limit=settings["limit"],
                parent_limit=settings.get("parent_limit", 768), overlap=settings.get("overlap"),
                boundary_model=settings.get("boundary_model", {}).get("key"), threshold=settings.get("threshold"),
                boundary_inputs=meta["source"].get("boundary_inputs"))


def active_path(library, key):
    state = library.collection(key)
    catalog.check_writable(state)
    if state["status"] != "ready" or not state["active_digest"]:
        raise ValueError("collection is not ready")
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
    reason = str(exc)
    if reason == MIGRATION_REQUIRED:
        return "retired_encoder", MIGRATION_REQUIRED
    if reason == "library is busy":
        return "busy", "Stop the other library process and retry."
    if reason == "cannot build an empty collection":
        return "invalid_request", "Import a document before building."
    if reason in ("unknown private collection", "unknown private document"):
        return "not_found", "Check the collection and document IDs with library list and library members."
    if isinstance(exc, AcquisitionError):
        if reason.startswith(("arXiv download", "PDF download timed out")):
            return "download_failed", "Check the arXiv link and connection or import a local PDF."
        if "exceeds size" in reason or "excessive declared" in reason:
            return "too_large", "Choose a PDF up to 32 MiB."
        return "invalid_document", "Check the link or choose an unencrypted text PDF with at most 100 pages."
    if isinstance(exc, MemoryError) or isinstance(exc.__cause__, MemoryError) or reason.startswith(
            ("insufficient available memory", "Docling memory limit")):
        return "memory_limit", "Free memory or use a smaller PDF, then retry."
    if reason.startswith("Docling timed out"):
        return "parser_timeout", "Extraction timed out. Try a smaller PDF."
    if isinstance(exc, ImportError) and exc.name in ("pypdfium2", "httpx"):
        return "intake_unavailable", "Install the intake or ingestion group before importing."
    if reason.startswith(("missing offline model", "incorrect cached file", "Missing pinned",
                          "install the ingestion dependency")) or "tokenizer checksum mismatch" in reason:
        return "assets_unavailable", "Install the ingestion group and verify pinned Docling and tokenizer files."
    if isinstance(exc, dense.EncoderUnavailable):
        return "encoder_unavailable", "Check the local-model group and pinned encoder files."
    if isinstance(exc, qdrant_index.Unavailable):
        return "projection_unavailable", "Check local Qdrant and projection ownership. Retry or use NumPy."
    if reason.startswith(("stored original", "stored document")):
        return "source_changed", "Verify the original PDF against a backup before retrying."
    if "Docling" in reason or reason.startswith(("partial extraction", "unsupported extraction",
                                               "incomplete page ranges", "non-contiguous page ranges",
                                               "provenance outside reported physical pages")):
        return "parser_failed", "Extraction failed. Inspect the PDF and check Docling before retrying."
    if reason in ("collection is not ready", "stale collection, rebuild required"):
        return "stale_bundle", "Check the originals and rebuild the collection before searching."
    return "service_unavailable", "Check collection settings, originals and local dependencies, then retry."


def fail(library, key, message):
    with library.db:
        library.db.execute("UPDATE collections SET status='failed',active_digest=NULL,last_error=? WHERE id=?",
                           (message, key))


def build(library, key, *, preset=None, model=None, chunk_profile=None):
    """No SQL transaction spans parsing or inference. Only a verified digest can become ready."""
    previous = library.collection(key)
    catalog.check_writable(previous)
    preset = previous["preset"] if preset is None else preset
    model = previous["model"] if model is None else model
    profile = catalog.resolve_profile(model, preset, chunk_profile, previous=previous)
    config = chunking.ChunkConfig(preset=preset, profile=profile)
    previous_members = library.members(key)
    if not previous_members:
        raise ValueError("cannot build an empty collection")
    # A retry must see the requested settings even if checking the originals or parser fails.
    try:
        with library.db:
            library.db.execute("UPDATE collections SET preset=?,model=?,chunk_profile=? WHERE id=?",
                               (preset, model, profile, key))
            library._invalidate(key)
            library.db.execute("UPDATE collections SET status='building' WHERE id=?", (key,))
        _check_fingerprint(previous, previous_members)
        state, members = inputs(library, key)
        parser = digest(docling_parser.parser_identity())
        cached = _reuse(library, key, previous, members, parser)
        keep = (key, previous["active_digest"]) if cached is not None else None
        records = []
        budget = config.budget()
        for member in library.members(key):
            doc = member["document_id"]
            inspection = (cached and cached.get(doc)) or docling_parser.inspect_document(library, key, doc)
            if any(w.startswith("partial_extraction:") for w in inspection.warnings):
                raise ValueError("partial extraction, retry before indexing")
            result = chunking.chunk_document(inspection, config, budget=budget)
            metadata = dict(title=inspection.title or member["reference"], attribution=member["reference"],
                            license="Unknown", reuse="Private collection")
            records.append((inspection, result, metadata))
        source = dict(dataset_id="u_" + key, name=state["name"], transform="private-pdf-v1", members=members,
                      fingerprint=state["fingerprint"], parser=parser, boundaries=config.boundaries(budget))
        if preset == "semantic":
            source["boundary_inputs"] = sum(group.unit_count for _, group, _ in records)
        with TemporaryDirectory(dir=library.staging, prefix=".build-") as tmp:
            stage = Path(tmp) / "lexical"
            meta = indexing.build_rows(stage, source, snapshot.private(records))
            if model != "lexical":
                target = Path(tmp) / "dense"
                meta = indexing.add_dense(stage, target, model)
                stage = target
            # Defer cleanup until staging succeeds. A parser change rules out reuse,
            # but the previous verified directory still belongs to this collection.
            library.cleanup(keep=keep)
            bundle = meta["bundle_id"]
            path = library.build_path(key, bundle)
            if path.exists() or path.is_symlink():
                owned = library.db.execute("SELECT 1 FROM owned_builds WHERE collection_id=? AND bundle_id=?",
                                           (key, bundle)).fetchone()
                if not owned:
                    raise ValueError("unowned build destination")
            else:
                with library.db:
                    library.db.execute("INSERT OR IGNORE INTO owned_builds VALUES (?,?,NULL)", (key, bundle))
                stage.rename(path)
            with indexing.open_index(path) as verified:
                if verified.manifest != meta:
                    raise ValueError("different build at digest path")
            current, current_members = inputs(library, key)
            if current != state or current_members != members:
                raise ValueError("inputs changed during build")
            with library.db:
                updated = library.db.execute("""UPDATE collections SET status='ready',active_digest=?
                    WHERE id=? AND status='building' AND fingerprint=?""", (bundle, key, state["fingerprint"]))
                if updated.rowcount != 1:
                    raise ValueError("build superseded")
        return meta
    except BaseException as exc:
        fail(library, key, diagnosis(exc)[1])
        raise


def project(library, key, *, repair=False):
    with indexing.open_index(active_path(library, key)) as index:
        verify_active(library, key, index.manifest)
        if not index.dense:
            raise ValueError("projection requires a dense build")
        with library.db:
            library.db.execute("UPDATE owned_builds SET projection_model=? WHERE collection_id=? AND bundle_id=?",
                               (index.manifest["dense"]["encoder"]["key"], key, index.manifest["bundle_id"]))
        try:
            return qdrant_index.build(index, rebuild=repair)
        except Exception as exc:
            raise qdrant_index.Unavailable("cannot verify projection, check the local service and ownership") from exc


def cleanup(library):
    """Retry by exact digest. A failed service cleanup leaves its ownership row intact."""
    library.cleanup()
    for key, bundle, model in library.retired():
        if model:
            meta = dict(bundle_id=bundle, source=dict(dataset_id="u_" + key), dense=dict(encoder=dense.PROFILES[model]))
            qdrant_index.remove_owned(meta)
            with library.db:
                library.db.execute("DELETE FROM owned_builds WHERE collection_id=? AND bundle_id=?", (key, bundle))


def retire(library):
    """Cleanup failure must not roll back already committed membership or activation."""
    try:
        cleanup(library)
    except (OSError, ValueError, sqlite3.Error, qdrant_index.Unavailable, ImportError):
        return True
    return False
