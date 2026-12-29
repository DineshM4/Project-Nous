"""Manage library collections, imports and verified PDF downloads."""

import json
import logging
from tempfile import SpooledTemporaryFile
from urllib.parse import unquote

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from ingestion import docling_parser, ingest_papers, library as catalog_db
from ingestion.contracts import MIGRATION_REQUIRED

from .. import collections, snapshot
from ..indexing import read_database
from ..registry import BUNDLE_ERRORS, BundleRegistry, CollectionBusy
from .errors import error
from .schemas import ArxivRequest, BuildRequest, CreateRequest


def pdf_response(data):
    # Never reopen the path after verification, even if membership changes while streaming.
    return StreamingResponse((data[i:i + 65536] for i in range(0, len(data), 65536)),
                             media_type="application/pdf", headers={"Cache-Control": "no-store",
                             "Content-Length": str(len(data)), "X-Content-Type-Options": "nosniff",
                             "Content-Security-Policy": "sandbox"})


def collections_router(registry: BundleRegistry) -> APIRouter:
    api = APIRouter()

    def summary(state, *, details=False):
        library = registry.library
        key = state["id"]
        alias = "u_" + key
        entry = registry.get(alias)
        if alias in registry.retired:
            state = dict(state, status="retired", last_error=MIGRATION_REQUIRED)
        if state["status"] == "ready" and (not entry or not entry.ready()):
            state = dict(state, status="failed", active_digest=None, last_error="Build changed. Rebuild to verify.")
            entry = None
        capabilities = entry.capabilities() if entry else dict(modes=[], dense_backends=[])
        if entry and not state["last_error"] and (reason := entry.vector_problem()):
            state = dict(state, last_error="Lexical search only. " + reason[1])
        result = dict(state, read_only=alias in registry.retired, bundle_alias=alias, pending=library.pending(key), **capabilities,
                      passage_count=entry.manifest["passage_count"] if entry else 0)
        if entry:
            result["chunking"] = collections.chunk_settings(entry.manifest)
        if details:
            members = library.members(key)
            if entry:
                with read_database(entry.directory) as db:
                    headers = {doc: json.loads(info) for doc, info in db.execute(
                        "SELECT document_id,inspection FROM documents")}
                for member in members:
                    header = headers[member["document_id"]]
                    member.update(title=header["title"], warnings=header["warnings"])
            result.update(members=members, member_count=len(members))
        return result

    def benchmark(key):
        entry = registry.get(key)
        ready = entry and entry.ready()
        return dict(id=key, bundle_alias=key, read_only=True, name=key, status="ready" if ready else "unavailable",
                    last_error=MIGRATION_REQUIRED if key in registry.retired else None,
                    preset="native", model=entry.manifest.get("dense", {}).get("encoder", {}).get("key", "lexical")
                    if ready else None, member_count=entry.manifest["document_count"] if ready else 0,
                    passage_count=entry.manifest["passage_count"] if ready else 0,
                    active_digest=entry.manifest["bundle_id"] if ready else None,
                    **(entry.capabilities() if ready else dict(modes=[], dense_backends=[])),
                    members=entry.papers if ready else [])

    def inspect_member(request, state, document):
        library = registry.library
        key = state["id"]
        if state["status"] != "ready":
            inspection = docling_parser.inspect_document(library, key, document)
            return dict(inspection=inspection, bundle_id=None, children=[])
        entry = registry.get("u_" + key)
        if not entry or not entry.ready():
            return error(request, "stale_bundle", 409, "Rebuild before inspecting this document.")
        with read_database(entry.directory) as db:
            inspection = snapshot.inspection(db, document)
            rows = db.execute("""SELECT c.passage_id,c.ordinal,c.parent_id,s.element_id,s.start,s.end
                FROM chunks c JOIN chunk_spans s USING(passage_id) WHERE c.document_id=?
                ORDER BY c.ordinal,s.position""", (document,))
            children = {}
            for pid, ordinal, parent, eid, start, end in rows:
                child = children.setdefault(pid, dict(passage_id=pid, ordinal=ordinal, parent_id=parent, spans=[]))
                child["spans"].append(dict(element_id=eid, start=start, end=end))
            return dict(inspection=inspection, bundle_id=state["active_digest"], children=list(children.values()))

    def manage(request, key, action, options=None):
        library = registry.library
        if not registry.writer.acquire(blocking=False):
            return error(request, "busy", 409, "Another library operation is in progress.")
        alias = "u_" + key
        old = None
        try:
            if action == "list":
                return ([summary(row) for row in library.collections()] if library else []) + [
                    benchmark(name) for name in registry.paths]
            if action == "detail" and key in registry.paths:
                return benchmark(key)
            if library is None or key in registry.paths:
                return error(request, "not_found", 404, "Private collection unavailable.")
            if action == "create":
                if not options.name.isprintable():
                    return error(request, "invalid_request", 422, "Use a printable collection name.")
                try:
                    catalog_db.resolve_profile(options.model, options.preset, options.chunk_profile)
                except ValueError:
                    return error(request, "invalid_request", 422, "Choose a compatible chunk profile.")
                return summary(library.create(**options.model_dump()), details=True)
            try:
                state = library.collection(key)
                if action in ("inspect", "source", "remove") and options is not None:
                    library.member(key, options)
            except ValueError:
                return error(request, "not_found", 404, "Unknown private resource.")
            if action == "detail":
                return summary(state, details=True)
            if action == "source":
                return pdf_response(library.read_original(key, options))
            if alias in registry.retired:
                return error(request, "retired_encoder", 409, MIGRATION_REQUIRED)
            if state["status"] == "building":
                return error(request, "busy", 409, "Wait for the build to finish, then refresh.")
            if action == "build":
                try:
                    catalog_db.resolve_profile(options.model or state["model"], options.preset or state["preset"],
                                               options.chunk_profile, previous=state)
                except ValueError:
                    return error(request, "invalid_request", 422, "Choose a compatible chunk profile.")
            if action == "inspect":
                return inspect_member(request, state, options)
            if action == "build" and state["status"] == "empty":
                return error(request, "invalid_request", 422, "Import a document before building.")
            try:
                old = registry.detach(alias)
            except CollectionBusy:
                return error(request, "busy", 409, "Collection is in use.")
            if action in ("import", "remove"):
                try:
                    if action == "remove":
                        library.remove(key, options)
                        return {"removed": options or key, "cleanup_pending": collections.retire(library)}
                    if isinstance(options, ArxivRequest):
                        result = ingest_papers.import_arxiv(library, key, options.arxiv)
                    else:
                        result = ingest_papers.import_pdf(library, key, *options)
                finally:
                    if old and library.db.execute("SELECT 1 FROM collections WHERE id=? AND active_digest=?",
                                                  (key, old.manifest["bundle_id"])).fetchone():
                        registry.restore(alias, old)
                return dict(result, cleanup_pending=collections.retire(library))
            if action == "build":
                collections.build(library, key, model=options.model, preset=options.preset,
                                  chunk_profile=options.chunk_profile)
            entry = registry.activate(key)
            return dict(summary(library.collection(key), details=True), bundle_id=entry.manifest["bundle_id"],
                        cleanup_pending=collections.retire(library))
        except (ingest_papers.AcquisitionError, *BUNDLE_ERRORS) as exc:
            if action == "source":
                return error(request, "not_found", 404, "Source unavailable.")
            code, message = collections.diagnosis(exc)
            if action == "build" and library is not None:
                # Restore only a still-registered, unchanged source. A committed digest survives
                # an error formatting the response or opening a transient service connection.
                state = library.collection(key)
                if state["status"] == "ready":
                    if old and old.ready() and old.manifest["bundle_id"] == state["active_digest"]:
                        registry.restore(alias, old)
                    elif registry.get(alias) is None:
                        try:
                            registry.activate(key)
                        except BUNDLE_ERRORS:
                            logging.warning("Published snapshot unavailable. Verify and restart.")
            if action == "remove":
                return error(request, "cleanup_failed", 503, "Check membership and retry pending library cleanup.")
            status = {"too_large": 413, "invalid_document": 422, "stale_bundle": 409}.get(code, 503)
            return error(request, code, status, message)
        finally:
            registry.writer.release()

    @api.post("/collections/{key}/build")
    def build(key: str, config: BuildRequest, request: Request):
        return manage(request, key, "build", config)

    @api.delete("/collections/{key}/documents/{document}")
    def remove_member(key: str, document: str, request: Request):
        return manage(request, key, "remove", document)

    @api.delete("/collections/{key}")
    def remove_collection(key: str, request: Request):
        return manage(request, key, "remove")

    @api.get("/collections/{key}/documents/{document}/source", response_class=Response)
    def original(key: str, document: str, request: Request):
        return manage(request, key, "source", document)

    @api.get("/collections")
    def list_collections(request: Request):
        return manage(request, "", "list")

    @api.post("/collections", status_code=201)
    def create(config: CreateRequest, request: Request):
        return manage(request, "", "create", config)

    @api.get("/collections/{key}")
    def detail(key: str, request: Request):
        return manage(request, key, "detail")

    @api.get("/collections/{key}/documents/{document}")
    def inspect(key: str, document: str, request: Request):
        return manage(request, key, "inspect", document)

    @api.post("/collections/{key}/documents", openapi_extra={"requestBody": {"required": True, "content": {
        "application/pdf": {"schema": {"type": "string", "format": "binary"}},
        "application/json": {"schema": ArxivRequest.model_json_schema()},
    }}})
    async def add_document(key: str, request: Request):
        media = request.headers.get("content-type", "").partition(";")[0].strip().lower()
        if media not in ("application/pdf", "application/json"):
            return error(request, "invalid_type", 415, "Send a PDF or an arXiv link.")
        limit = ingest_papers.MAX_PDF_BYTES if media == "application/pdf" else 2048
        declared = request.headers.get("content-length")
        if declared and (not declared.isdecimal() or len(declared) > 12 or int(declared) > limit):
            return error(request, "too_large", 413, "Document exceeds size limit.")
        with SpooledTemporaryFile(max_size=1024 * 1024) as body:
            async for chunk in request.stream():
                if body.tell() + len(chunk) > limit:
                    return error(request, "too_large", 413, "Document exceeds size limit.")
                body.write(chunk)
            if not body.tell() or declared and body.tell() != int(declared):
                return error(request, "invalid_document", 422, "Empty or incomplete document.")
            body.seek(0)
            if media == "application/json":
                try:
                    options = ArxivRequest.model_validate_json(body.read())
                except ValueError:
                    return error(request, "invalid_request", 422, "Provide one HTTPS arXiv link.")
            else:
                options = (unquote(request.headers.get("x-filename", "paper.pdf")), body)
            return await run_in_threadpool(manage, request, key, "import", options)

    return api
