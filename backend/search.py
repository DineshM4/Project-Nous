"""HTTP contracts, startup verification and routes for Retrieval Lab.

backend.app mounts this router with the UI. backend.retrieval.search owns ranking.
"""

import json
import logging
import sqlite3
from contextlib import asynccontextmanager, nullcontext
from collections import Counter
from threading import Lock
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, StringConstraints

from ingestion import ingest_papers, scifact, library as catalog_db
from ingestion.contracts import ROOT, Contract, Digest, PaperLocation, PrivateLocation, RecordLocation, Text

from . import collections, dense, qdrant_index, reranker, retrieval
from .context import (DEFAULT_CONTEXT_TOKENS, MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS, Expansion,
                      SearchContext, search_with_context)
from .indexing import SearchIndex, open_index, read_database


# One public alias per collection. Each dense bundle already includes the lexical index.
DEFAULT_BUNDLES = {
    "fixture": (ingest_papers.FIXTURE, ROOT / "work/demo-dense", ROOT / "work/demo-lex"),
    "papers": (ingest_papers.PAPERS, ROOT / "work/papers-dense", ROOT / "work/phase-b/papers-lex"),
    "scifact": (scifact.DATASET, ROOT / "work/scifact-dense", ROOT / "work/phase-b/scifact-lex"),
}
BundleAlias = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class HealthQuery(Contract):
    bundle_alias: BundleAlias | None = None


class SearchRequest(Contract):
    bundle_alias: BundleAlias
    expected_bundle_id: Digest | None = None
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=retrieval.MAX_QUERY_LENGTH)]
    document_ids: list[Annotated[Text, Field(max_length=256)]] | None = Field(
        default=None, min_length=1, max_length=retrieval.MAX_DOCUMENTS)
    mode: Literal["lexical", "dense", "hybrid"] = "lexical"
    dense_backend: Literal["numpy", "qdrant", "qdrant-exact"] | None = None
    component_depth: int | None = Field(default=None, strict=True, ge=1, le=retrieval.MAX_DEPTH)
    rrf_constant: int | None = Field(default=None, strict=True, ge=1, le=retrieval.MAX_RRF_CONSTANT)
    rerank: bool = Field(default=False, strict=True)
    k: int = Field(default=retrieval.DEFAULT_TOP_K, strict=True, ge=1, le=retrieval.MAX_TOP_K)
    expansion: Expansion = "flat"
    mmr_lambda: float | None = Field(default=None, strict=True, ge=0, le=1)
    context_tokens: int = Field(default=DEFAULT_CONTEXT_TOKENS, strict=True, ge=MIN_CONTEXT_TOKENS, le=MAX_CONTEXT_TOKENS)


class SearchHit(Contract):
    rank: int
    score: float
    passage_id: str
    document_id: str
    dataset_id: str
    text: str
    content_sha256: Digest
    locator: Annotated[PaperLocation | PrivateLocation | RecordLocation, Field(discriminator="kind")]
    attribution: str | dict
    license: str | dict
    reuse: str
    title: str | None = None


class BranchHit(Contract):
    passage_id: str
    rank: int
    score: float
    contribution: float | None


class QdrantTrace(Contract):
    collection: str
    exact: bool
    ef: int | None


class RankMovement(Contract):
    passage_id: str
    before_rank: int
    after_rank: int
    displacement: int
    retrieval_score: float
    score: float


class RerankTrace(Contract):
    key: str
    model: str
    revision: str
    snapshot_sha256: Digest
    max_wordpieces: int
    activation: Literal["identity"]
    device: str
    batch_size: int
    pool_size: int
    movements: list[RankMovement]


class SearchResult(Contract):
    mmr: list[str] | None
    reranker: RerankTrace | None
    qdrant: QdrantTrace | None
    branches: dict[str, list[BranchHit]]
    timings_ms: dict[str, float]
    encoder: dict | None
    query_truncated: bool
    request_id: str
    bundle_id: Digest
    dataset_id: str
    config: SearchRequest
    results: list[SearchHit]
    context: SearchContext
    retrieval_ms: float
    packing_ms: float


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
    vectors: dense.DenseRows | None
    modes: tuple[str, ...]
    qdrant_collection: str | None
    originals: tuple[Path, ...]
    approved_count: int | None

    def ready(self):
        try:
            return self.stamps == fingerprint(self.directory, self.originals)
        except OSError:
            return False


def error(request, code, status, message):
    return JSONResponse({"error": {"code": code, "request_id": request.state.request_id, "message": message}},
                        status_code=status)


async def invalid_search(request: Request, exc: RequestValidationError):
    fields = {item["loc"][:2] for item in exc.errors()}
    if fields.intersection({("body", "mode"), ("body", "dense_backend"), ("body", "backend")}):
        return error(request, "unsupported_backend", 422, "Choose an available mode and backend.")
    messages = {
        "query": f"Enter a query of 1 to {retrieval.MAX_QUERY_LENGTH} characters.",
        "k": f"Choose an integer k from 1 to {retrieval.MAX_TOP_K}.",
        "context_tokens": f"Choose a token budget from {MIN_CONTEXT_TOKENS} to {MAX_CONTEXT_TOKENS}.",
        "document_ids": f"Select 1 to {retrieval.MAX_DOCUMENTS} document IDs or omit the filter.",
        "component_depth": f"Choose an integer component depth from k to {retrieval.MAX_DEPTH}.",
        "rrf_constant": f"Choose an integer RRF constant from 1 to {retrieval.MAX_RRF_CONSTANT}.",
        "bundle_alias": "Choose a registered bundle alias.",
    }
    for key, message in messages.items():
        if ("body", key) in fields:
            return error(request, "invalid_request", 422, message)
    return error(request, "invalid_request", 422, "Invalid search configuration or JSON body.")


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
            if source["dataset_id"] != dataset or expect_dense != (index.dense is not None):
                raise ValueError("wrong dataset or index type for alias")
            if dataset == scifact.DATASET and not scifact.matches_release(source):
                raise ValueError("unexpected SciFact release")
        papers = []
        if private or source.get("transform") == "canonical-pdf-block-v1":
            rows = index.db.execute("SELECT document_id, metadata FROM documents ORDER BY document_id")
            papers = [{"id": doc, "title": json.loads(data)["title"] if private
                       else json.loads(data)["attribution"]["title"]} for doc, data in rows]
        modes = ("lexical",)
        if index.dense and dense.available(index.manifest["dense"]["encoder"]):
            modes = retrieval.MODES
            try:
                qdrant_index.verify(index)
            except qdrant_index.Unavailable:
                logging.info("Optional projection unavailable for %s", directory.name)
        approved_count = None
        if source["dataset_id"] == ingest_papers.PAPERS:
            approved_count = index.db.execute("SELECT count(*) FROM elements").fetchone()[0]
        entry = RegisteredBundle(directory, index.manifest, stamps, papers, index.dense,
                                 modes, index.qdrant_collection, originals, approved_count)
        if not entry.ready():
            raise ValueError("snapshot changed during registration")
        return entry


class BuildRequest(Contract):
    model: Literal["minilm", "bge-m3", "lexical"] | None = None
    preset: Literal["fixed", "sliding", "structure", "semantic"] | None = None


class ProjectRequest(Contract):
    repair: bool = Field(default=False, strict=True)


def search_router(bundles=None, library_root=None):
    paths = DEFAULT_BUNDLES if bundles is None else {alias: (None, path, None) for alias, path in bundles.items()}
    verified: dict[str, RegisteredBundle] = {}
    readers = Counter()
    guard = Lock()
    writer = Lock()
    library = None
    failures = (OSError, ValueError, TypeError, KeyError, sqlite3.Error, ImportError, dense.EncoderUnavailable)

    def activate(key):
        entry = register(collections.active_path(library, key), library=library, key=key)
        with guard:
            verified["u_" + key] = entry

    @asynccontextmanager
    async def lifespan(api):
        nonlocal library
        verified.clear()
        for alias, (dataset, preferred, fallback) in paths.items():
            for directory in (preferred, fallback):
                if directory is None or not directory.exists():
                    continue
                try:
                    verified[alias] = register(directory, dataset, directory == preferred)
                    break
                except failures as exc:
                    logging.warning("Skipping %s for %s (%s)", directory.name, alias, type(exc).__name__)
        owner = catalog_db.catalog(library_root) if library_root else nullcontext()
        with owner as library:
            for state in library.collections() if library else ():
                if state["status"] == "ready":
                    try:
                        activate(state["id"])
                    except failures:
                        collections.fail(library, state["id"])
            try:
                yield
            finally:
                verified.clear()
                library = None

    api = APIRouter(lifespan=lifespan)

    def mutate(request, key, action, options=None):
        if request.url.hostname not in ("localhost", "127.0.0.1", "::1", "testserver") or (
                request.headers.get("origin") not in (None, str(request.base_url).rstrip("/"))):
            return error(request, "forbidden", 403, "Use the local application origin.")
        if library is None:
            return error(request, "not_found", 404, "Private collection unavailable.")
        if not writer.acquire(blocking=False):
            return error(request, "busy", 409, "Another library operation is in progress.")
        alias = "u_" + key
        try:
            try:
                state = library.collection(key)
                if action == "remove" and options is not None:
                    library.member(key, options)
            except ValueError:
                return error(request, "not_found", 404, "Unknown private resource.")
            if action == "build" and state["status"] == "empty":
                return error(request, "invalid_request", 422, "Import a document before building.")
            with guard:
                if readers[alias]:
                    return error(request, "busy", 409, "Collection is in use.")
                verified.pop(alias, None)
            if action == "remove":
                library.remove(key, options)
                return {"removed": options or key, "cleanup_pending": collections.retire(library)}
            if action == "build":
                collections.build(library, key, **options.model_dump())
            else:
                try:
                    collections.project(library, key, repair=options.repair)
                except (qdrant_index.Unavailable, *failures):
                    return error(request, "service_unavailable", 503, "Projection failed. Check Qdrant and retry.")
                finally:
                    if state["status"] == "ready":
                        activate(key)
            if action == "build":
                activate(key)
            return {"bundle_alias": alias, "bundle_id": verified[alias].manifest["bundle_id"],
                    "cleanup_pending": collections.retire(library)}
        except failures:
            if action == "build":
                collections.fail(library, key)
            if action == "remove":
                return error(request, "service_unavailable", 503, "Check membership and retry pending library cleanup.")
            return error(request, "service_unavailable", 503, "Collection operation failed. Check local inputs and retry.")
        finally:
            writer.release()

    @api.post("/collections/{key}/build")
    def build(key: str, config: BuildRequest, request: Request):
        return mutate(request, key, "build", config)

    @api.post("/collections/{key}/projection")
    def project(key: str, config: ProjectRequest, request: Request):
        return mutate(request, key, "project", config)

    @api.delete("/collections/{key}/documents/{document}")
    def remove_member(key: str, document: str, request: Request):
        return mutate(request, key, "remove", document)

    @api.delete("/collections/{key}")
    def remove_collection(key: str, request: Request):
        return mutate(request, key, "remove")

    @api.get("/collections/{key}/documents/{document}/source", response_class=Response)
    def original(key: str, document: str, request: Request):
        if library is None or "u_" + key not in verified:
            return error(request, "not_found", 404, "Source unavailable.")
        if not writer.acquire(blocking=False):
            return error(request, "busy", 409, "Library is busy.")
        try:
            library.member(key, document)
            data = library.read_original(key, document)
            return Response(data, media_type="application/pdf", headers={"Cache-Control": "no-store",
                            "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox"})
        except (OSError, ValueError):
            return error(request, "not_found", 404, "Source unavailable.")
        finally:
            writer.release()

    def backends(entry):
        if "dense" not in entry.modes:
            return []
        return qdrant_index.BACKENDS if entry.qdrant_collection else ["numpy"]

    @api.get("/search/catalog")
    def catalog():
        return [{**({"name": entry.manifest["source"]["name"]} if "name" in entry.manifest["source"] else {}),
                 **({"approved_count": entry.approved_count} if entry.approved_count else {}),
                 "encoder": entry.manifest.get("dense", {}).get("encoder", {}).get("key"),
                 "bundle_alias": alias, "bundle_id": entry.manifest["bundle_id"],
                 "document_count": entry.manifest["document_count"], "passage_count": entry.manifest["passage_count"],
                 "dataset_id": entry.manifest["source"]["dataset_id"], "papers": entry.papers, "modes": entry.modes,
                 "dense_backends": backends(entry)}
                for alias, entry in verified.copy().items() if entry.ready()]

    @api.get("/search/healthz")
    def health(response: Response, query: Annotated[HealthQuery, Query()]):
        entries = verified.copy()
        aliases = [query.bundle_alias] if query.bundle_alias is not None else entries
        available = {alias: entries[alias].manifest["bundle_id"] for alias in aliases
                     if alias in entries and entries[alias].ready()}
        if not available:
            response.status_code = 503
        return {"status": "ready" if available else "unavailable", "bundles": available}

    @api.post("/search", response_model=SearchResult)
    def run_search(config: SearchRequest, request: Request):
        if not retrieval.supports_backend(config.mode, config.dense_backend):
            return error(request, "unsupported_backend", 422, "Lexical search does not use a dense backend.")
        # The request names a registered alias. The response also identifies the exact build.
        alias = config.bundle_alias
        with guard:
            entry = verified.get(alias)
            if entry:
                readers[alias] += 1
        if entry:
            try:
                return execute(config, request, entry)
            finally:
                with guard:
                    readers[alias] -= 1
        if alias.startswith("u_") or config.expected_bundle_id is not None:
            return error(request, "stale_bundle", 409, "Refresh the catalog and retry.")
        if alias not in paths:
            if config.mode != "lexical":
                return error(request, "unsupported_backend", 422, "Select a registered dense bundle.")
            return error(request, "unknown_bundle", 422, "Choose a registered bundle.")
        return error(request, "service_unavailable", 503, "The selected bundle is unavailable.")

    def execute(config, request, entry):
        if (config.expected_bundle_id is not None and config.expected_bundle_id != entry.manifest["bundle_id"]):
            return error(request, "stale_bundle", 409, "Refresh the catalog and retry.")
        if not entry.ready():
            return error(request, "service_unavailable", 503, "The selected bundle is unavailable.")
        if config.mode not in entry.modes:
            return error(request, "unsupported_backend", 422, "Mode unavailable for this bundle.")
        if config.mmr_lambda is not None and "dense" not in entry.modes:
            return error(request, "unsupported_backend", 422, "MMR requires compatible local vectors.")
        if config.dense_backend in ("qdrant", "qdrant-exact") and not entry.qdrant_collection:
            return error(request, "service_unavailable", 503, "Qdrant was not verified at startup. Restart after setup.")
        try:
            # All SQLite operations, including close, run on this synchronous worker.
            with read_database(entry.directory) as db:
                # Reject a directory swap between the first stamp check and opening SQLite.
                if not entry.ready():
                    return error(request, "service_unavailable", 503, "The selected bundle changed.")
                ranked = search_with_context(
                    SearchIndex(db, entry.manifest, entry.vectors, entry.qdrant_collection), config.query,
                    context_tokens=config.context_tokens, expansion=config.expansion, mmr_lambda=config.mmr_lambda,
                    mode=config.mode, top_k=config.k, document_ids=config.document_ids,
                    component_depth=config.component_depth, rrf_constant=config.rrf_constant,
                    dense_backend=config.dense_backend, rerank=config.rerank)
        except reranker.PairTooLong as exc:
            return error(request, "pair_too_long", 422, str(exc))
        except reranker.Unavailable:
            return error(request, "reranker_unavailable", 503,
                         "Check the local MiniLM cross-encoder or turn off reranking.")
        except qdrant_index.Unavailable:
            return error(request, "service_unavailable", 503, "Qdrant unavailable. Select NumPy or verify the collection.")
        except dense.InputTooLong as exc:
            return error(request, "input_too_long", 422, str(exc))
        except dense.EncoderUnavailable:
            return error(request, "service_unavailable", 503, "The local encoder is unavailable.")
        except sqlite3.Error:
            return error(request, "service_unavailable", 503, "The search index could not be read.")
        except ValueError:
            return error(request, "invalid_request", 422, "Check document IDs, component depth and RRF settings.")
        settings = {name: ranked[name] for name in ("document_ids", "dense_backend", "component_depth", "rrf_constant")}
        return SearchResult(mmr=ranked["mmr"], qdrant=ranked["qdrant"], reranker=ranked["reranker"],
                            branches=ranked["branches"], timings_ms=ranked["timings_ms"],
                            encoder=ranked["encoder"], query_truncated=ranked["query_truncated"],
                            request_id=request.state.request_id, bundle_id=ranked["bundle_id"],
                            dataset_id=ranked["dataset_id"], results=ranked["results"],
                            config=config.model_copy(update=settings), context=ranked["context"],
                            retrieval_ms=ranked["retrieval_ms"], packing_ms=ranked["packing_ms"])

    return api


async def identify(request: Request, call_next):
    request.state.request_id = uuid4().hex
    start = perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    if request.url.path == "/search":
        logging.getLogger(__name__).info("search request_id=%s status=%d elapsed_ms=%.2f",
                                         request.state.request_id, response.status_code,
                                         (perf_counter() - start) * 1000)
    return response
