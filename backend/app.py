"""Serve Retrieval Lab, the search API and the pinned synthetic PDFs."""

from hashlib import sha256
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ingestion.contracts import ROOT
from ingestion.library import DEFAULT_ROOT
from ingestion.ingest_papers import DEMO_ROOT, FIXTURE, pdf_manifest

from .api.collections import collections_router
from .api.errors import invalid_search
from .api.middleware import identify
from .api.passages import passage_router
from .api.search import search_router
from .registry import BundleRegistry


def create_app(bundles: dict[str, Path] | None = None, *, library_root: Path | None = None, frontend_dist: Path = ROOT / "frontend/dist"):
    registry = BundleRegistry(bundles, library_root)
    api = FastAPI(title="Nous Retrieval Lab", lifespan=registry.lifespan)
    api.include_router(collections_router(registry))
    api.include_router(search_router(registry))
    api.include_router(passage_router(registry))
    api.add_exception_handler(RequestValidationError, invalid_search)
    api.middleware("http")(identify)

    # Only the pinned synthetic documents are served from the checkout.
    sources = {p.pdf.path: p.pdf.pin.sha256 for p in pdf_manifest(FIXTURE).papers}

    @api.get(f"/{DEMO_ROOT}/{{path:path}}", response_class=Response, include_in_schema=False)
    def source_pdf(path: str):
        source = f"{DEMO_ROOT}/{path}"
        if source not in sources:
            raise HTTPException(status_code=404)
        try:
            content = (ROOT / source).read_bytes()
        except OSError as exc:
            raise HTTPException(status_code=503, detail="Fixture PDF unavailable.") from exc
        if sha256(content).hexdigest() != sources[source]:
            raise HTTPException(status_code=503, detail="Fixture PDF failed verification.")
        return Response(content, media_type="application/pdf")

    assets = frontend_dist / "assets"
    has_assets = assets.is_dir()
    if has_assets:
        api.mount("/assets", StaticFiles(directory=assets), name="frontend-assets")

    @api.get("/", response_class=FileResponse, include_in_schema=False)
    def lab():
        index_html = frontend_dist / "index.html"
        if not has_assets or not index_html.is_file():
            raise HTTPException(status_code=503, detail="Build the frontend and restart the service.")
        return FileResponse(index_html, media_type="text/html", headers={"Cache-Control": "no-cache"})

    return api


app = create_app(library_root=DEFAULT_ROOT)
