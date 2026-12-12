"""Read-only Retrieval Lab API. Run with uvicorn backend.search:app."""

import json
import logging
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, StringConstraints

from ingestion.contracts import Contract, Digest, PageLocator, SourceSpan, Text

from .context import EMPTY_CONTEXT_BYTES, MAX_CONTEXT_BYTES, SearchContext, pack_ranked
from .indexing import ROOT
from .lexical_index import LexicalIndex, open_lexical
from .retrieval import search


DEFAULT_BUNDLES = {
    "fixture": ROOT / "work/demo-lex",
    "papers-local": ROOT / "work/phase-b/papers-lex",
    "scifact": ROOT / "work/phase-b/scifact-lex",
}


class SearchRequest(Contract):
    bundle_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1024)]
    document_ids: list[Annotated[Text, Field(max_length=256)]] | None = Field(default=None, min_length=1, max_length=100)
    mode: Literal["lexical"] = "lexical"
    k: int = Field(default=10, strict=True, ge=1, le=50)
    context_bytes: int = Field(default=3200, strict=True, ge=EMPTY_CONTEXT_BYTES, le=MAX_CONTEXT_BYTES)


class PaperLocation(PageLocator):
    revision: str
    source_link: str
    source_spans: list[SourceSpan]


class RecordLocation(Contract):
    kind: Literal["dataset_record"]
    record_id: str
    release: str | None = None
    fields: dict[str, tuple[int, int]] | None = None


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


class SearchResult(Contract):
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
    for name in ("bundle.json", "index.sqlite"):
        stat = (directory / name).lstat()
        stamps.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(stamps)


@dataclass(frozen=True)
class RegisteredBundle:
    directory: Path
    manifest: dict
    stamps: tuple
    papers: list[dict]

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
        return error(request, "unsupported_backend", 422, "Only lexical search with SQLite FTS5 is available.")
    messages = {
        "query": "Enter a query of 1 to 1024 characters.",
        "k": "Choose an integer k from 1 to 50.",
        "context_bytes": f"Choose a byte budget from {EMPTY_CONTEXT_BYTES} to {MAX_CONTEXT_BYTES}.",
        "document_ids": "Select 1 to 100 document IDs or omit the filter.",
        "bundle_id": "Choose a registered bundle alias.",
    }
    for key, message in messages.items():
        if ("body", key) in fields:
            return error(request, "invalid_request", 422, message)
    return error(request, "invalid_request", 422, "Invalid search configuration or JSON body.")


def search_router(bundles=None, *, health_path="/healthz"):
    paths = dict(DEFAULT_BUNDLES if bundles is None else bundles)
    verified: dict[str, RegisteredBundle] = {}

    @asynccontextmanager
    async def lifespan(api):
        verified.clear()
        for alias, directory in paths.items():
            try:
                stamps = fingerprint(directory)
                with open_lexical(directory) as index:
                    papers = []
                    if index.manifest["source"].get("transform") == "canonical-pdf-block-v1":
                        rows = index.db.execute("SELECT paper_version_id, metadata FROM papers ORDER BY paper_version_id")
                        papers = [{"id": key, "title": json.loads(data)["attribution"]["title"]} for key, data in rows]
                    entry = RegisteredBundle(directory, index.manifest, stamps, papers)
                    if entry.ready():
                        verified[alias] = entry
            except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
                logging.warning("Search bundle %s unavailable (%s)", alias, type(exc).__name__)
        yield
        verified.clear()

    api = APIRouter(lifespan=lifespan)

    @api.get("/search/catalog")
    def catalog():
        return [{"alias": alias, "bundle_id": entry.manifest["bundle_id"],
                 "dataset_id": entry.manifest["source"]["dataset_id"], "papers": entry.papers}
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
        if config.bundle_id not in paths:
            return error(request, "unknown_bundle", 422, "Choose a registered bundle.")
        entry = verified.get(config.bundle_id)
        if entry is None or not entry.ready():
            return error(request, "service_unavailable", 503, "The selected bundle is unavailable.")
        uri = (entry.directory / "index.sqlite").absolute().as_uri() + "?mode=ro&immutable=1"
        try:
            # All SQLite operations, including close, run on this synchronous worker.
            with closing(sqlite3.connect(uri, uri=True)) as db:
                if not entry.ready():
                    return error(request, "service_unavailable", 503, "The selected bundle changed.")
                start = perf_counter()
                ranked = search(LexicalIndex(db, entry.manifest), config.query,
                                top_k=config.k, document_ids=config.document_ids)
                retrieved = perf_counter()
        except sqlite3.Error:
            return error(request, "service_unavailable", 503, "The search index could not be read.")
        except ValueError:
            return error(request, "invalid_request", 422, "Check the selected document IDs.")
        packing_start = perf_counter()
        context = pack_ranked(ranked["results"], config.context_bytes)
        packing_ms = (perf_counter() - packing_start) * 1000
        return SearchResult(request_id=request.state.request_id, bundle_id=ranked["bundle_id"],
                            dataset_id=ranked["dataset_id"], results=ranked["results"],
                            config=config.model_copy(update={"document_ids": ranked["document_ids"]}),
                            context=context, retrieval_ms=(retrieved - start) * 1000, packing_ms=packing_ms)

    return api


def create_app(bundles: dict[str, Path] | None = None):
    api = FastAPI(title="Nous Retrieval Lab")
    api.include_router(search_router(bundles))
    api.add_exception_handler(RequestValidationError, invalid_search)

    @api.middleware("http")
    async def identify(request: Request, call_next):
        request.state.request_id = uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    return api


app = create_app()
