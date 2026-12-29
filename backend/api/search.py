"""Expose the verified catalog and handle search requests."""

from typing import Annotated

from fastapi import APIRouter, Query, Request, Response

from ingestion.contracts import MIGRATION_REQUIRED

from .. import retrieval, rewriting, search_service
from ..registry import BundleRegistry
from .errors import error
from .schemas import HealthQuery, SearchRequest, SearchResult


def search_router(registry: BundleRegistry) -> APIRouter:
    api = APIRouter()

    @api.get("/search/catalog")
    def catalog():
        available = rewriting.available()
        return [{"rewrite_available": available,
                 **({"name": entry.manifest["source"]["name"]} if "name" in entry.manifest["source"] else {}),
                 **({"approved_count": entry.approved_count} if entry.approved_count else {}),
                 "encoder": entry.manifest.get("dense", {}).get("encoder", {}).get("key"),
                 "bundle_alias": alias, "bundle_id": entry.manifest["bundle_id"],
                 "document_count": entry.manifest["document_count"], "passage_count": entry.manifest["passage_count"],
                 "dataset_id": entry.manifest["source"]["dataset_id"], "papers": entry.papers, **entry.capabilities()}
                for alias, entry in registry.snapshot().items() if entry.ready()]

    @api.get("/search/healthz")
    def health(response: Response, query: Annotated[HealthQuery, Query()]):
        entries = registry.snapshot()
        aliases = [query.bundle_alias] if query.bundle_alias is not None else entries
        available = {alias: entries[alias].manifest["bundle_id"] for alias in aliases
                     if alias in entries and entries[alias].ready()}
        if not available:
            response.status_code = 503
        return {"status": "ready" if available else "unavailable", "bundles": available,
                "capabilities": {alias: entries[alias].capabilities() for alias in available}}

    @api.post("/search", response_model=SearchResult)
    def run_search(config: SearchRequest, request: Request):
        if (config.reuse is not None) != (config.rewrite and config.generate):
            return error(request, "invalid_request", 422, "Reuse the displayed rewrite only when requesting an answer.")
        if not retrieval.supports_backend(config.mode, config.dense_backend):
            return error(request, "unsupported_backend", 422, "Lexical search does not use a dense backend.")
        # The request names a registered alias. The response also identifies the exact build.
        alias = config.bundle_alias
        with registry.read(alias) as entry:
            if entry is not None:
                try:
                    return search_service.execute(config, request.state.request_id, entry)
                except search_service.SearchFailure as exc:
                    return error(request, exc.code, exc.status, str(exc))
        if alias in registry.retired:
            return error(request, "retired_encoder", 409, MIGRATION_REQUIRED)
        if alias.startswith("u_") or config.expected_bundle_id is not None:
            return error(request, "stale_bundle", 409, "Refresh the catalog and retry.")
        if alias not in registry.paths:
            if config.mode != "lexical":
                return error(request, "unsupported_backend", 422, "Select a registered dense bundle.")
            return error(request, "unknown_bundle", 422, "Choose a registered bundle.")
        return error(request, "service_unavailable", 503, "The selected bundle is unavailable.")

    return api
