"""Build, verify and search local Nous indexes."""

import argparse
import json
import sqlite3
from pathlib import Path
from typing import get_args
from uuid import uuid4

from ingestion import scifact
from ingestion.contracts import ROOT, MIGRATION_REQUIRED, RETIRED_ENCODERS, CollectionModel, Preset
from ingestion.library import DEFAULT_MODEL, DEFAULT_ROOT
from ingestion.ingest_papers import FIXTURE, FULL_PAPERS, AcquisitionError, acquire_papers, pdf_manifest

from . import collections, dense, indexing, qdrant_index, reranker, retrieval
from .context import DEFAULT_CONTEXT_TOKENS, search_with_context


def _backend(value):
    if value == "numpy":
        raise argparse.ArgumentTypeError("NumPy retired. Migrate the bundle and choose qdrant-exact.")
    return value


def _ranking_options(search, default_k):
    search.add_argument("--query", required=True)
    search.add_argument("--context-tokens", type=int, default=DEFAULT_CONTEXT_TOKENS)
    search.add_argument("--expansion", choices=("flat", "neighbors", "parent"), default="flat")
    search.add_argument("--mmr-lambda", type=float)
    search.add_argument("--mmr-relevance", choices=get_args(retrieval.MMRRelevance), default="cosine",
                        help="use cosine similarity or normalized cross-encoder scores for MMR relevance")
    search.add_argument("--mmr-pool", type=int, help="select top k from this many reranked hybrid hits using MMR")
    search.add_argument("--mode", choices=retrieval.MODES, default="lexical")
    search.add_argument("--component-depth", type=int)
    search.add_argument("--rrf-constant", type=int)
    search.add_argument("--dense-backend", type=_backend, choices=qdrant_index.BACKENDS,
                        help="dense/hybrid default to qdrant-exact. Use qdrant for approximate search.")
    search.add_argument("--top-k", type=int, default=default_k)
    search.add_argument("--rerank", action="store_true", help="rescore the top max(k, 20) with local MiniLM")
    search.add_argument("--document-id", action="append", dest="document_ids", help="repeat for more documents")


def _collection_options(parser, *, create=False):
    parser.add_argument("--preset", choices=get_args(Preset), default="structure" if create else None)
    parser.add_argument("--chunk-profile", choices=dense.PROFILES)
    parser.add_argument("--model", choices=get_args(CollectionModel), default=DEFAULT_MODEL if create else None)


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m backend.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    library = commands.add_parser("library", help="manage private papers and inspect extraction before building")
    library.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    actions = library.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    actions.add_parser("cleanup", help="retry removal of detached originals and owned indexes")
    create = actions.add_parser("create")
    create.add_argument("name")
    _collection_options(create, create=True)
    help_text = {"migrate": "import the active v3 dense build offline, preserving the rollback copy",
                 "rollback": "restore the matching protected v3 build offline for use with the previous code",
                 "verify": "check the active snapshot, originals and any Qdrant points"}
    for action in ("build", "verify", "migrate", "rollback", "search", "members", "import", "inspect", "chunks", "remove"):
        sub = actions.add_parser(action, help=help_text.get(action))
        sub.add_argument("collection")
        if action == "migrate":
            sub.add_argument("--dry-run", action="store_true", help="read-only plan for the active v3 build")
        if action == "build":
            _collection_options(sub)
        if action == "search":
            _ranking_options(sub, 5)
        if action == "import":
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("--pdf", type=Path)
            source.add_argument("--arxiv")
        if action in ("inspect", "chunks"):
            sub.add_argument("document")
        if action == "chunks":
            sub.add_argument("--preset", choices=get_args(Preset))
            sub.add_argument("--profile", choices=dense.PROFILES)
            sub.add_argument("--boundary-model", choices=dense.PROFILES)
            sub.add_argument("--limit", type=int)
            sub.add_argument("--parent-limit", type=int)
            sub.add_argument("--overlap", type=int)
            sub.add_argument("--minimum", type=int)
            sub.add_argument("--threshold", type=float)
            sub.add_argument("--no-hierarchy", action="store_true")
        if action == "remove":
            sub.add_argument("--document", help="omit to remove the entire collection")

    fetch = commands.add_parser("fetch-papers", help="fetch missing pinned PDFs or check the cache")
    fetch.add_argument("--offline", action="store_true", help="require all manifest PDFs in the cache")

    build = commands.add_parser("build", help="build a lexical index from local sources")
    build.add_argument("collection", choices=("fixture", "papers", "scifact"),
                       help="papers indexes the full text of all eight research PDFs locally")
    build.add_argument("--input", type=Path, help="pinned SciFact zip or extracted directory")
    build.add_argument("--out", type=Path, required=True)

    extend = commands.add_parser("add-dense", help="extend a lexical index with aligned local encoder vectors")
    extend.add_argument("--window-profile", choices=dense.PROFILES)
    extend.add_argument("--model", choices=dense.PROFILES, default=DEFAULT_MODEL)
    extend.add_argument("--from-bundle", type=Path, required=True)
    extend.add_argument("--out", type=Path, required=True)

    migrate = commands.add_parser("migrate", help="import an offline v3 dense built-in without re-encoding")
    migrate.add_argument("--bundle", type=Path, required=True, help="protected legacy source")
    migrate.add_argument("--out", type=Path, required=True, help="distinct v4 destination")
    migrate.add_argument("--dry-run", action="store_true", help="verify inputs and report the plan without writing")
    verify = commands.add_parser("verify", help="check index integrity, sources and row alignment")
    search = commands.add_parser("search", help="rank passages and pack a context")
    for command in (verify, search):
        command.add_argument("--bundle", type=Path, required=True)
    _ranking_options(search, retrieval.DEFAULT_TOP_K)
    args = parser.parse_args(argv)
    if args.command == "build" and (args.collection == "scifact") != (args.input is not None):
        parser.error("--input is required for SciFact and unavailable for pinned PDF collections")
    return args


def run_library(args):
    from ingestion.ingest_papers import import_arxiv, import_pdf
    from ingestion.library import catalog, check_writable, resolve_profile


    if args.action in ("migrate", "rollback"):
        from . import migration

        with (migration.inspect_catalog if getattr(args, "dry_run", False) else catalog)(args.root) as library:
            if args.action == "rollback":
                return migration.rollback(library, args.collection)
            return migration.migrate(None, None, dry_run=args.dry_run, library=library, key=args.collection)

    with catalog(args.root) as library:
        if args.action in ("import", "remove", "inspect", "chunks"):
            check_writable(library.collection(args.collection))
        if args.action == "build":
            meta = collections.build(library, args.collection, preset=args.preset, model=args.model,
                                     chunk_profile=args.chunk_profile)
            return {"bundle_alias": meta["source"]["dataset_id"], "bundle_id": meta["bundle_id"],
                    "model": meta.get("dense", {}).get("encoder", {}).get("key", "lexical"),
                    "chunking": collections.chunk_settings(meta),
                    "passage_count": meta["passage_count"], "cleanup_pending": collections.retire(library)}
        if args.action in ("search", "verify"):
            with indexing.open_index(collections.active_path(library, args.collection)) as index:
                collections.verify_active(library, args.collection, index.manifest)
                return verify_index(index) if args.action == "verify" else run_search(index, args)
        if args.action == "list":
            rows = library.collections()
            for row in rows:
                row["pending"] = library.pending(row["id"])
                row["read_only"] = row["model"] in RETIRED_ENCODERS
                if row["read_only"]:
                    row.update(status="retired", last_error=MIGRATION_REQUIRED)
            return rows
        if args.action == "create":
            return library.create(args.name, args.preset, args.model, args.chunk_profile)
        if args.action == "cleanup":
            collections.cleanup(library)
            return {"cleanup": "complete"}
        if args.action == "members":
            return library.members(args.collection)
        if args.action == "remove":
            library.remove(args.collection, args.document)
            return {"removed": args.document or args.collection, "cleanup_pending": collections.retire(library)}
        if args.action == "import":
            if args.arxiv is not None:
                result = import_arxiv(library, args.collection, args.arxiv)
            else:
                if args.pdf.is_symlink() or not args.pdf.is_file():
                    raise ValueError("expected a regular local PDF")
                with args.pdf.open("rb") as stream:
                    result = import_pdf(library, args.collection, args.pdf.name, stream)
            if collections.retire(library):
                result["cleanup_pending"] = True
            return result
        from ingestion.docling_parser import inspect_document

        if args.action == "inspect":
            if library.collection(args.collection)["status"] == "ready":
                with indexing.open_index(collections.active_path(library, args.collection)) as index:
                    collections.verify_active(library, args.collection, index.manifest)
                    library.member(args.collection, args.document)
                    return indexing.snapshot.inspection(index.db, args.document).model_dump(mode="json")
            return inspect_document(library, args.collection, args.document).model_dump(mode="json")

        from dataclasses import asdict
        from .chunking import ChunkConfig, chunk_document

        state = library.collection(args.collection)
        profile = args.profile or resolve_profile(state["model"], args.preset or state["preset"], previous=state)
        limits = {k: v for k, v in vars(args).items() if k in ("limit", "parent_limit") and v is not None}
        config = ChunkConfig(preset=args.preset or state["preset"], profile=profile, **limits,
                             boundary_model=args.boundary_model, overlap=args.overlap, minimum=args.minimum,
                             threshold=args.threshold, hierarchy=not args.no_hierarchy)
        budget = config.budget()
        config.boundaries(budget)
        document = inspect_document(library, args.collection, args.document)
        return asdict(chunk_document(document, config, budget=budget))


def run(args):
    if args.command == "library":
        return run_library(args)
    if args.command == "fetch-papers":
        return acquire_papers(pdf_manifest(FULL_PAPERS), ROOT, offline=args.offline)
    if args.command == "build":
        if args.collection == "scifact":
            records = scifact.scifact_records(args.input)
        else:
            from ingestion.normalize import pdf_records

            datasets = {"fixture": FIXTURE, "papers": FULL_PAPERS}
            records = pdf_records(datasets[args.collection])
        return indexing.build_lexical(args.out, *records)
    if args.command == "migrate":
        from .migration import migrate

        return migrate(args.bundle, args.out, dry_run=args.dry_run)
    if args.command == "add-dense":
        return indexing.add_dense(args.from_bundle, args.out, args.model, window_profile=args.window_profile)

    with indexing.open_index(args.bundle) as index:
        if index.manifest["source"].get("transform") == "private-pdf-v1":
            raise ValueError("use library search or library verify with the active collection")
        return verify_index(index) if args.command == "verify" else run_search(index, args)


def verify_index(index):
    if index.dense:
        return dict(index.manifest, qdrant=qdrant_index.verify(index))
    if "dense" in index.manifest:
        raise collections.MigrationRequired("legacy dense build. Run migrate --dry-run before importing it into Qdrant.")
    return index.manifest


def run_search(index, args):
    if "dense" in index.manifest and not index.dense and (args.mode != "lexical" or args.mmr_lambda is not None):
        raise collections.MigrationRequired("legacy dense build. Migrate it to local Qdrant first.")
    trace = search_with_context(index, args.query, top_k=args.top_k, document_ids=args.document_ids,
                                mode=args.mode, component_depth=args.component_depth, rerank=args.rerank,
                                rrf_constant=args.rrf_constant, dense_backend=args.dense_backend,
                                context_tokens=args.context_tokens, expansion=args.expansion, mmr_lambda=args.mmr_lambda,
                                mmr_pool=args.mmr_pool, mmr_relevance=args.mmr_relevance)
    return {**trace, "request_id": uuid4().hex, "context": trace["context"].model_dump()}


def main(argv=None):
    args = parse_args(argv)
    try:
        print(json.dumps(run(args), indent=2, ensure_ascii=False))
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error, ImportError, AcquisitionError, MemoryError,
            RuntimeError, IndexError) as error:
        if args.command == "library":
            message = collections.diagnosis(error)[1]
            if isinstance(error, reranker.Unavailable):
                message = "Check the pinned cross-encoder files or turn off reranking."
            elif isinstance(error, (reranker.PairTooLong, dense.InputTooLong)):
                message = "Shorten the query or disable reranking."
            raise SystemExit(f"library failed: {message}") from None
        raise SystemExit(f"{args.command} failed: {error}") from error


if __name__ == "__main__":
    main()
