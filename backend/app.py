"""Local browser service for search and the verified comparison fixture."""

import json
import os
import sqlite3
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ingestion.contracts import CorpusManifest

from .comparison import compare
from .generation import GenerationProvider, GenerationReply, GenerationRequest
from .indexing import ROOT, open_index
from .search import invalid_search, search_router
from .schemas import ComparisonError, ComparisonInput, ComparisonResult, ErrorEnvelope


FIXTURES = ROOT / "tests/fixtures/comparisons"
INDEX_DIR = ROOT / "work/ui-fixture-index"
LEGACY_INDEX_DIR = ROOT / "work/comparison-fixture-index"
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
    extra_cells = json.loads((FIXTURES / "field-guide-cells.json").read_bytes())

    def replay(request: GenerationRequest) -> GenerationReply:
        if example == "invalid-citation":
            return GenerationReply(json.dumps(payload), {})
        selected = {paper["paper_version_id"] for paper in json.loads(request.context)["papers"]}
        cells = [cell for cell in payload["cells"] + extra_cells if cell["paper_version_id"] in selected]
        ids = {cell["cell_id"] for cell in cells}
        synthesis = [claim for claim in payload["synthesis"] if ids.issuperset(claim["cell_ids"])]
        return GenerationReply(json.dumps({"cells": cells, "synthesis": synthesis or None}), {})

    return replay


class BundleUnavailable(Exception):
    """The comparison fixture could not be opened or verified."""


def create_app(*, index_dir: Path | None = None, provider: GenerationProvider | None = None,
               search_bundles: dict[str, Path] | None = None,
               frontend_dist: Path = ROOT / "frontend/dist"):
    if os.getenv("NOUS_MODE", "fixture") != "fixture":
        raise ValueError("the local HTTP service currently supports NOUS_MODE=fixture")
    if index_dir is None:
        index_dir = LEGACY_INDEX_DIR if LEGACY_INDEX_DIR.exists() and not INDEX_DIR.exists() else INDEX_DIR
    if provider is None:
        provider = fixture_provider(os.getenv("NOUS_FIXTURE_EXAMPLE", "complete"))
    manifest = CorpusManifest.model_validate_json((FIXTURES / "sources/manifest.json").read_bytes())
    sources = {p.pdf.path: p.pdf.pin for p in manifest.papers}
    papers = [{"paper_version_id": p.paper_version_id, "title": p.attribution.title,
               "source_path": p.pdf.path, "page_count": p.pdf.pin.page_count} for p in manifest.papers]
    paper_ids = frozenset(p.paper_version_id for p in manifest.papers)

    # The original two-paper index predates the third fixture PDF.
    original_ids = frozenset(json.loads((FIXTURES / "complete.json").read_bytes())["paper_version_ids"])
    original = manifest.model_copy(update={"papers": [p for p in manifest.papers if p.paper_version_id in original_ids]})
    expected_digests = {
        paper_ids: sha256(manifest.snapshot_bytes()).hexdigest(),
        original_ids: sha256(original.snapshot_bytes()).hexdigest(),
    }

    @contextmanager
    def verified_index():
        # SQLite connections are thread-bound. Open and close on the endpoint's worker thread.
        with ExitStack() as resources:
            try:
                index = resources.enter_context(open_index(index_dir, expected_encoder="fixture"))
                indexed_ids = frozenset(row[0] for row in index.db.execute("SELECT paper_version_id FROM papers"))
                if index.metadata["manifest_sha256"] != expected_digests[indexed_ids]:
                    raise ValueError("index differs from the fixture source manifest")
            except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
                raise BundleUnavailable from exc
            yield index, indexed_ids

    api = FastAPI(title="Project Nous")
    api.include_router(search_router(search_bundles, health_path="/search/healthz"))

    @api.middleware("http")
    async def identify_request(request: Request, call_next):
        request.state.request_id = uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        if not request.url.path.startswith("/search"):
            response.headers["X-Nous-Mode"] = "fixture"
        return response

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        if request.url.path.startswith("/search"):
            return await invalid_search(request, exc)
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
        with verified_index() as (_, indexed_ids):
            return {"mode": "fixture", "papers": [p for p in papers if p["paper_version_id"] in indexed_ids]}

    @api.get("/tests/fixtures/{path:path}", response_class=Response, include_in_schema=False)
    def source_pdf(path: str):
        source = f"tests/fixtures/{path}"
        pin = sources.get(source)
        if pin is None:
            raise HTTPException(status_code=404)
        try:
            content = (ROOT / source).read_bytes()
        except OSError as exc:
            raise BundleUnavailable from exc
        if sha256(content).hexdigest() != pin.sha256:
            raise BundleUnavailable
        return Response(content, media_type="application/pdf")

    @api.post("/comparisons", response_model=ComparisonResult,
              responses={status: {"model": ErrorEnvelope} for status in set(HTTP_STATUS.values())})
    def comparison(selection: ComparisonInput, request: Request):
        request_id = request.state.request_id
        if not paper_ids.issuperset(selection.paper_version_ids):
            return error_response(ComparisonError(code="invalid_request", request_id=request_id))
        with verified_index() as (index, _):
            result = compare(index, selection, provider=provider, request_id=request_id)
        if isinstance(result, ErrorEnvelope):
            return error_response(result.error)
        return result

    assets = frontend_dist / "assets"
    has_assets = assets.is_dir()
    if has_assets:
        api.mount("/assets", StaticFiles(directory=assets), name="frontend-assets")

    @api.get("/", response_class=FileResponse, include_in_schema=False)
    @api.get("/lab", response_class=FileResponse, include_in_schema=False)
    def browser_screen():
        index_html = frontend_dist / "index.html"
        if not has_assets or not index_html.is_file():
            raise HTTPException(status_code=503, detail="Build the frontend and restart the fixture service.")
        return FileResponse(index_html, media_type="text/html", headers={"Cache-Control": "no-cache"})

    return api


app = create_app()
