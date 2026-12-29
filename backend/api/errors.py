"""Map request validation failures to stable client error codes."""

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .. import retrieval
from ..context import MAX_CONTEXT_TOKENS, MIN_CONTEXT_TOKENS


def error(request, code, status, message):
    return JSONResponse({"error": {"code": code, "request_id": request.state.request_id, "message": message}},
                        status_code=status)


async def invalid_search(request: Request, exc: RequestValidationError):
    if request.url.path.startswith("/collections"):
        return error(request, "invalid_request", 422, "Check the collection name, settings and identifiers.")
    fields = {item["loc"][:2] for item in exc.errors()}
    if fields.intersection({("body", "mode"), ("body", "dense_backend"), ("body", "backend")}):
        if any(item.get("input") == "numpy" and item["loc"][:2] == ("body", "dense_backend") for item in exc.errors()):
            return error(request, "unsupported_backend", 422, "NumPy retired. Migrate the bundle and use qdrant-exact.")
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
