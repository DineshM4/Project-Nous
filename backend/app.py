"""Local HTTP interface for the verified two-paper comparison fixture."""

import json
import os
import sqlite3
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .comparison import compare
from .generation import GenerationProvider, GenerationReply
from .indexing import ROOT, open_index
from .schemas import ComparisonError, ComparisonInput, ComparisonResult, ErrorEnvelope


FIXTURES = ROOT / "tests/fixtures/comparisons"
INDEX_DIR = ROOT / "work/comparison-fixture-index"
HTTP_STATUS = {
    "invalid_request": 422,
    "rate_limited": 429,
    "invalid_model_output": 502,
    "provider_failure": 502,
    "provider_refusal": 502,
    "provider_timeout": 504,
    "service_unavailable": 503,
}


def error_response(error: ComparisonError):
    envelope = ErrorEnvelope(schema_version=1, error=error)
    return JSONResponse(envelope.model_dump(mode="json"), status_code=HTTP_STATUS[error.code])


def fixture_provider(example: str) -> GenerationProvider:
    if example not in {"complete", "abstention", "invalid-citation"}:
        raise ValueError("unknown fixture example")
    payload = json.loads((FIXTURES / f"{example}.json").read_bytes())
    reply = GenerationReply(json.dumps({key: payload[key] for key in ("cells", "synthesis")}), {})
    return lambda _: reply


class BundleUnavailable(Exception):
    """The comparison fixture could not be opened or verified."""


def create_app(*, index_dir: Path = INDEX_DIR, provider: GenerationProvider | None = None):
    if os.getenv("NOUS_MODE", "fixture") != "fixture":
        raise ValueError("the local HTTP service currently supports NOUS_MODE=fixture")
    if provider is None:
        provider = fixture_provider(os.getenv("NOUS_FIXTURE_EXAMPLE", "complete"))
    manifest = json.loads((FIXTURES / "sources/manifest.json").read_bytes())
    papers = [{"paper_version_id": paper["paper_version_id"], "title": paper["attribution"]["title"]}
              for paper in manifest["papers"]]
    paper_ids = {paper["paper_version_id"] for paper in papers}

    @contextmanager
    def verified_index():
        # SQLite connections are thread-bound. Open and close on the endpoint's worker thread.
        with ExitStack() as resources:
            try:
                index = resources.enter_context(open_index(index_dir, expected_encoder="fixture"))
                indexed_ids = {row[0] for row in index.db.execute("SELECT paper_version_id FROM papers")}
                if indexed_ids != paper_ids:
                    raise ValueError("index does not contain the comparison fixture")
            except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
                raise BundleUnavailable from exc
            yield index

    api = FastAPI(title="Project Nous")

    @api.middleware("http")
    async def identify_request(request: Request, call_next):
        request.state.request_id = uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Nous-Mode"] = "fixture"
        return response

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return error_response(ComparisonError(code="invalid_request", request_id=request.state.request_id))

    @api.exception_handler(BundleUnavailable)
    async def unavailable(request: Request, exc: BundleUnavailable):
        return error_response(ComparisonError(code="service_unavailable", request_id=request.state.request_id))

    @api.get("/healthz")
    def health():
        with verified_index():
            return {"status": "ready", "mode": "fixture"}

    @api.get("/papers")
    def library():
        with verified_index():
            return {"mode": "fixture", "papers": papers}

    @api.post("/comparisons", response_model=ComparisonResult,
              responses={status: {"model": ErrorEnvelope} for status in set(HTTP_STATUS.values())})
    def comparison(selection: ComparisonInput, request: Request):
        request_id = request.state.request_id
        if not paper_ids.issuperset(selection.paper_version_ids):
            return error_response(ComparisonError(code="invalid_request", request_id=request_id))
        with verified_index() as index:
            result = compare(index, selection, provider=provider, request_id=request_id)
        if isinstance(result, ErrorEnvelope):
            return error_response(result.error)
        return result

    return api


app = create_app()
