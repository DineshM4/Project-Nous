"""HTTP contracts, startup verification and routes for Retrieval Lab.

backend.app mounts this router with the UI. backend.retrieval.search owns ranking.
"""

import json
import logging
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, StringConstraints

from ingestion import scifact
from ingestion.contracts import Contract, CorpusManifest, Digest, PaperLocation, RecordLocation, Text

from . import dense, qdrant_index
from .context import EMPTY_CONTEXT_BYTES, MAX_CONTEXT_BYTES, SearchContext, search_with_context
from .indexing import ROOT
from .lexical_index import LexicalIndex, open_lexical
from .retrieval import MODES, supports_backend


DEFAULT_BUNDLES = {
    "fixture": (ROOT / "work/demo-lex", "nous-fixture"),
    "papers-local": (ROOT / "work/phase-b/papers-lex", "nous-approved-papers"),
    "scifact": (ROOT / "work/phase-b/scifact-lex", scifact.DATASET),
    "fixture-dense": (ROOT / "work/demo-dense", "nous-fixture"),
    "papers-dense": (ROOT / "work/papers-dense", "nous-approved-papers"),
    "scifact-dense": (ROOT / "work/scifact-dense", scifact.DATASET),
}


def _check_registration(alias, dataset, index, papers):
    source = index.manifest["source"]
    if source["dataset_id"] != dataset or alias.endswith("-dense") != (index.dense is not None):
        raise ValueError("wrong dataset or index type for alias")
    if dataset == scifact.DATASET and not scifact.matches_release(source):
        raise ValueError("unexpected SciFact release")
    if dataset == "nous-fixture":
        path = ROOT / "tests/fixtures/comparisons/sources/manifest.json"
        manifest = CorpusManifest.model_validate_json(path.read_bytes())
        ids = {paper["id"] for paper in papers}
        selected = [p for p in manifest.papers if p.paper_version_id in ids]
        snapshot = manifest.model_copy(update={"papers": selected}).snapshot_bytes()
        if len(selected) != len(ids) or source["input_sha256"]["manifest.json"] != sha256(snapshot).hexdigest():
            raise ValueError("unexpected fixture source manifest")


class SearchRequest(Contract):
    bundle_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1024)]
    document_ids: list[Annotated[Text, Field(max_length=256)]] | None = Field(default=None, min_length=1, max_length=100)
    mode: Literal["lexical", "dense", "hybrid"] = "lexical"
    dense_backend: Literal["numpy", "qdrant", "qdrant-exact"] | None = None
    component_depth: int | None = Field(default=None, strict=True, ge=1, le=100)
    rrf_constant: int | None = Field(default=None, strict=True, ge=1, le=1000)
    k: int = Field(default=10, strict=True, ge=1, le=50)
    context_bytes: int = Field(default=3200, strict=True, ge=EMPTY_CONTEXT_BYTES, le=MAX_CONTEXT_BYTES)


class SearchHit(Contract):
    rank: int
    score: float
    passage_id: str
    document_id: str
    dataset_id: str
    text: str
    content_sha256: Digest
    locator: Annotated[PaperLocation | RecordLocation, Field(discriminator="kind")]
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


class SearchResult(Contract):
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
    generation: Literal["not_run"] = "not_run"
    citation_validation: Literal["not_run"] = "not_run"


def fingerprint(directory):
    # Compare cheap file identities on requests. Full hashes and FTS checks run at startup.
    stamps = []
    for name in sorted(directory.iterdir()):
        stat = name.lstat()
        stamps.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(stamps)


@dataclass(frozen=True)
class RegisteredBundle:
    directory: Path
    manifest: dict
    stamps: tuple
    papers: list[dict]
    vectors: dense.DenseRows | None
    modes: tuple[str, ...]

    def ready(self):
        try:
            return self.stamps == fingerprint(self.directory)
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
        "query": "Enter a query of 1 to 1024 characters.",
        "k": "Choose an integer k from 1 to 50.",
        "context_bytes": f"Choose a byte budget from {EMPTY_CONTEXT_BYTES} to {MAX_CONTEXT_BYTES}.",
        "document_ids": "Select 1 to 100 document IDs or omit the filter.",
        "component_depth": "Choose an integer component depth from k to 100.",
        "rrf_constant": "Choose an integer RRF constant from 1 to 1000.",
        "bundle_id": "Choose a registered bundle alias.",
    }
    for key, message in messages.items():
        if ("body", key) in fields:
            return error(request, "invalid_request", 422, message)
    return error(request, "invalid_request", 422, "Invalid search configuration or JSON body.")


def search_router(bundles=None, *, health_path="/healthz"):
    paths = DEFAULT_BUNDLES if bundles is None else {alias: (path, None) for alias, path in bundles.items()}
    verified: dict[str, RegisteredBundle] = {}

    @asynccontextmanager
    async def lifespan(api):
        verified.clear()
        encoder_ready = None
        for alias, (directory, dataset) in paths.items():
            try:
                stamps = fingerprint(directory)
                with open_lexical(directory) as index:
                    papers = []
                    if index.manifest["source"].get("transform") == "canonical-pdf-block-v1":
                        rows = index.db.execute("SELECT paper_version_id, metadata FROM papers ORDER BY paper_version_id")
                        papers = [{"id": key, "title": json.loads(data)["attribution"]["title"]} for key, data in rows]
                    if dataset is not None:
                        _check_registration(alias, dataset, index, papers)
                    if index.dense is not None and encoder_ready is None:
                        encoder_ready = dense.available()
                    modes = MODES if index.dense is not None and encoder_ready else ("lexical",)
                    entry = RegisteredBundle(directory, index.manifest, stamps, papers, index.dense, modes)
                    if entry.ready():
                        verified[alias] = entry
            except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
                logging.warning("Search bundle %s unavailable (%s)", alias, type(exc).__name__)
        yield
        verified.clear()

    api = APIRouter(lifespan=lifespan)

    def backends(entry):
        if "dense" not in entry.modes:
            return []
        return qdrant_index.BACKENDS if qdrant_index.available(entry.manifest) else ["numpy"]

    @api.get("/search/catalog")
    def catalog():
        return [{"alias": alias, "bundle_id": entry.manifest["bundle_id"],
                 "dataset_id": entry.manifest["source"]["dataset_id"], "papers": entry.papers, "modes": entry.modes,
                 "dense_backends": backends(entry)}
                for alias, entry in verified.items() if entry.ready()]

    @api.get(health_path)
    def health(response: Response, bundle_id: str | None = None):
        aliases = [bundle_id] if bundle_id is not None else paths
        available = {alias: verified[alias].manifest["bundle_id"] for alias in aliases
                     if alias in verified and verified[alias].ready()}
        if not available:
            response.status_code = 503
        return {"status": "ready" if available else "unavailable", "bundles": available}

    @api.post("/search", response_model=SearchResult)
    def run_search(config: SearchRequest, request: Request):
        if not supports_backend(config.mode, config.dense_backend):
            return error(request, "unsupported_backend", 422, "Lexical search does not use a dense backend.")
        # The request names a registered alias. The response also identifies the exact build.
        alias = config.bundle_id
        if alias not in paths:
            if config.mode != "lexical":
                return error(request, "unsupported_backend", 422, "Select a registered dense bundle.")
            return error(request, "unknown_bundle", 422, "Choose a registered bundle.")
        entry = verified.get(alias)
        if entry is None or not entry.ready():
            return error(request, "service_unavailable", 503, "The selected bundle is unavailable.")
        if config.mode not in entry.modes:
            return error(request, "unsupported_backend", 422, "Mode unavailable for this bundle.")
        uri = (entry.directory / "index.sqlite").absolute().as_uri() + "?mode=ro&immutable=1"
        try:
            # All SQLite operations, including close, run on this synchronous worker.
            with closing(sqlite3.connect(uri, uri=True)) as db:
                # Reject a directory swap between the first stamp check and opening SQLite.
                if not entry.ready():
                    return error(request, "service_unavailable", 503, "The selected bundle changed.")
                ranked = search_with_context(
                    LexicalIndex(db, entry.manifest, entry.vectors), config.query, context_bytes=config.context_bytes,
                    mode=config.mode, top_k=config.k, document_ids=config.document_ids,
                    component_depth=config.component_depth, rrf_constant=config.rrf_constant,
                    dense_backend=config.dense_backend)
        except qdrant_index.Unavailable:
            return error(request, "service_unavailable", 503, "Qdrant unavailable. Select NumPy or verify the collection.")
        except dense.EncoderUnavailable:
            return error(request, "service_unavailable", 503, "The local encoder is unavailable.")
        except sqlite3.Error:
            return error(request, "service_unavailable", 503, "The search index could not be read.")
        except ValueError:
            return error(request, "invalid_request", 422, "Check document IDs, component depth and RRF settings.")
        settings = {name: ranked[name] for name in ("document_ids", "dense_backend", "component_depth", "rrf_constant")}
        return SearchResult(qdrant=ranked["qdrant"], branches=ranked["branches"], timings_ms=ranked["timings_ms"],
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


def create_app(bundles: dict[str, Path] | None = None):
    api = FastAPI(title="Nous Retrieval Lab")
    api.include_router(search_router(bundles))
    api.add_exception_handler(RequestValidationError, invalid_search)

    api.middleware("http")(identify)
    return api


app = create_app()
