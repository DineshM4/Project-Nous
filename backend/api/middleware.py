"""Local access, request identity and privacy headers."""

import logging
from time import perf_counter
from uuid import uuid4

from fastapi import Request

from .errors import error


async def identify(request: Request, call_next):
    request.state.request_id = uuid4().hex
    start = perf_counter()
    if request.url.hostname not in ("localhost", "127.0.0.1", "::1") or (
            request.method not in ("GET", "HEAD") and request.headers.get("origin") not in (
                None, str(request.base_url).rstrip("/"))):
        response = error(request, "forbidden", 403, "Use the local application origin.")
    else:
        response = await call_next(request)
    if request.url.path.startswith(("/collections", "/search")):
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Request-ID"] = request.state.request_id
    if request.url.path == "/search":
        logging.getLogger("backend.search").info("search request_id=%s status=%d elapsed_ms=%.2f",
                                         request.state.request_id, response.status_code,
                                         (perf_counter() - start) * 1000)
    return response
