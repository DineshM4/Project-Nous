"""Build, verify and search local Nous indexes."""

import argparse
import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from ingestion import scifact
from ingestion.contracts import ROOT
from ingestion.ingest_papers import FIXTURE, PAPERS, AcquisitionError, acquire_papers, pdf_manifest

from . import dense, indexing, qdrant_index, retrieval
from .context import DEFAULT_CONTEXT_BYTES, search_with_context


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m backend.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-papers", help="fetch missing pinned PDFs or check the cache")
    fetch.add_argument("--offline", action="store_true", help="require all eight PDFs in the cache")

    build = commands.add_parser("build", help="build a lexical index from local sources")
    build.add_argument("collection", choices=("fixture", "papers", "scifact"))
    build.add_argument("--input", type=Path, help="pinned SciFact zip or extracted directory")
    build.add_argument("--out", type=Path, required=True)

    extend = commands.add_parser("add-dense", help="extend a lexical index with aligned MiniLM vectors")
    extend.add_argument("--from-bundle", type=Path, required=True)
    extend.add_argument("--out", type=Path, required=True)

    verify = commands.add_parser("verify", help="check index integrity, sources and row alignment")
    project = commands.add_parser("build-qdrant", help="project a dense index into local Qdrant")
    project.add_argument("--rebuild", action="store_true",
                         help="delete and recreate the dedicated collection with the app stopped")
    search = commands.add_parser("search", help="rank passages and pack a context")
    for command in (verify, project, search):
        command.add_argument("--bundle", type=Path, required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--mode", choices=retrieval.MODES, default="lexical")
    search.add_argument("--component-depth", type=int)
    search.add_argument("--rrf-constant", type=int)
    search.add_argument("--dense-backend", choices=qdrant_index.BACKENDS)
    search.add_argument("--top-k", type=int, default=retrieval.DEFAULT_TOP_K)
    search.add_argument("--context-bytes", type=int, default=DEFAULT_CONTEXT_BYTES)
    search.add_argument("--document-id", action="append", dest="document_ids", help="repeat for more documents")
    args = parser.parse_args(argv)
    if args.command == "build" and (args.collection == "scifact") != (args.input is not None):
        parser.error("--input is required for SciFact and unavailable for pinned PDF collections")
    return args


def run(args):
    if args.command == "fetch-papers":
        return acquire_papers(pdf_manifest(PAPERS), ROOT, offline=args.offline)
    if args.command == "build":
        if args.collection == "scifact":
            records = scifact.scifact_records(args.input)
        else:
            from ingestion.normalize import pdf_records

            records = pdf_records(FIXTURE if args.collection == "fixture" else PAPERS)
        return indexing.build_lexical(args.out, *records)
    if args.command == "add-dense":
        return indexing.add_dense(args.from_bundle, args.out)

    with indexing.open_index(args.bundle) as index:
        if args.command == "verify":
            return index.manifest
        if args.command == "build-qdrant":
            from qdrant_client.http.exceptions import ApiException

            try:
                return qdrant_index.build(index, rebuild=args.rebuild)
            except ApiException as exc:
                raise qdrant_index.Unavailable("check the local service and retry the offline build") from exc
        if args.dense_backend in ("qdrant", "qdrant-exact"):
            qdrant_index.verify(index)
        trace = search_with_context(index, args.query, top_k=args.top_k, document_ids=args.document_ids,
                                    mode=args.mode, component_depth=args.component_depth,
                                    rrf_constant=args.rrf_constant, dense_backend=args.dense_backend,
                                    context_bytes=args.context_bytes)
        return {**trace, "request_id": uuid4().hex, "context": trace["context"].model_dump()}


def main(argv=None):
    args = parse_args(argv)
    try:
        print(json.dumps(run(args), indent=2, ensure_ascii=False))
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error, ImportError, AcquisitionError,
            dense.EncoderUnavailable, qdrant_index.Unavailable) as error:
        raise SystemExit(f"{args.command} failed: {error}") from error


if __name__ == "__main__":
    main()
