"""HTTP contracts, startup verification and routes for Retrieval Lab.

backend.app mounts this router with the UI. backend.retrieval.search owns ranking.
"""

import hmac
import json
import logging
import sqlite3
from contextlib import asynccontextmanager, nullcontext
from collections import Counter
from threading import Lock
from dataclasses import dataclass
from pathlib import Path
from tempfile import SpooledTemporaryFile
from urllib.parse import unquote
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import Field, StringConstraints

from ingestion import docling_parser, ingest_papers, scifact, library as catalog_db
from ingestion.contracts import (ROOT, CollectionModel, Contract, Digest, EncoderKey, MIGRATION_REQUIRED,
                                 PaperLocation, Preset, PrivateLocation, RETIRED_ENCODERS, RecordLocation, Text)

from . import answers, collections, dense, qdrant_index, reranker, retrieval, rewriting, snapshot, token_windows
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
    generate: bool = Field(default=False, strict=True)
    bundle_alias: BundleAlias
    expected_bundle_id: Digest | None = None
    query: rewriting.Question
    rewrite: bool = Field(default=False, strict=True)
    reuse: rewriting.Rewrite | None = Field(default=None, exclude=True)
    document_ids: list[Annotated[Text, Field(max_length=256)]] | None = Field(
        default=None, min_length=1, max_length=retrieval.MAX_DOCUMENTS)
    mode: Literal["lexical", "dense", "hybrid"] = "lexical"
    dense_backend: Literal["qdrant", "qdrant-exact"] | None = None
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
    rewrite: rewriting.Rewrite
    answer: answers.Answer | None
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


def check_original(config, entry):
    """Reject overlong original inputs before sending them. Pair lengths depend on retrieved text."""
    if config.mode != "lexical" or config.mmr_lambda is not None:
        spec = entry.manifest["dense"]["encoder"]
        budget = token_windows.TokenBudget.for_model(spec["key"])
        if budget.count(spec["query_prompt"] + config.query) > spec["max_wordpieces"]:
            raise dense.InputTooLong
    if config.rerank:
        tokens = reranker.load().tokenizer(config.query, truncation=False, verbose=False)
        if len(tokens["input_ids"]) + 1 >= reranker.SPEC["max_wordpieces"]:
            raise reranker.PairTooLong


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
    rows: dense.DenseRows | None
    encoder_ready: bool
    originals: tuple[Path, ...]
    approved_count: int | None

    def vector_problem(self):
        if "dense" not in self.manifest:
            return "unsupported_backend", "This is a lexical-only bundle."
        if self.rows is None:
            return "migration_required", "Migrate the legacy dense build to local Qdrant."
        if not self.encoder_ready:
            return "encoder_unavailable", "Check the pinned encoder files and restart."
        return None

    def capabilities(self):
        problem = self.vector_problem()
        if not problem:
            try:
                qdrant_index.verify(SearchIndex(None, self.manifest, self.rows), full=False)
            except qdrant_index.Unavailable as exc:
                problem = collections.diagnosis(exc)
        return dict(modes=("lexical",) if problem else retrieval.MODES,
                    dense_backends=[] if problem else qdrant_index.BACKENDS,
                    vector_error=problem[0] if problem and "dense" in self.manifest else None)

    def ready(self):
        try:
            return self.stamps == fingerprint(self.directory, self.originals)
        except OSError:
            return False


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
            if source["dataset_id"] != dataset or expect_dense != ("dense" in index.manifest):
                raise ValueError("wrong dataset or index type for alias")
            if dataset == scifact.DATASET and not scifact.matches_release(source):
                raise ValueError("unexpected SciFact release")
        papers = []
        if private or source.get("transform") == "canonical-pdf-block-v1":
            rows = index.db.execute("SELECT document_id, metadata FROM documents ORDER BY document_id")
            papers = [{"id": doc, "title": json.loads(data)["title"] if private
                       else json.loads(data)["attribution"]["title"]} for doc, data in rows]
        encoder_ready = index.dense is not None and dense.available(index.manifest["dense"]["encoder"])
        if encoder_ready:
            try:
                qdrant_index.verify(index)
            except qdrant_index.Unavailable:
                logging.info("Dense search unavailable. Keeping the verified SQLite snapshot.")
        approved_count = None
        if source["dataset_id"] == ingest_papers.PAPERS:
            approved_count = index.db.execute("SELECT count(*) FROM elements").fetchone()[0]
        entry = RegisteredBundle(directory, index.manifest, stamps, papers, index.dense,
                                 encoder_ready, originals, approved_count)
        if not entry.ready():
            raise ValueError("snapshot changed during registration")
        return entry


class CreateRequest(Contract):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    model: CollectionModel = catalog_db.DEFAULT_MODEL
    chunk_profile: EncoderKey | None = None
    preset: Preset = "structure"


class ArxivRequest(Contract):
    arxiv: Annotated[str, StringConstraints(min_length=1, max_length=256)]


class BuildRequest(Contract):
    model: CollectionModel | None = None
    chunk_profile: EncoderKey | None = None
    preset: Preset | None = None


def pdf_response(data):
    # Never reopen the path after verification, even if membership changes while streaming.
    return StreamingResponse((data[i:i + 65536] for i in range(0, len(data), 65536)),
                             media_type="application/pdf", headers={"Cache-Control": "no-store",
                             "Content-Length": str(len(data)), "X-Content-Type-Options": "nosniff",
                             "Content-Security-Policy": "sandbox"})


def search_router(bundles=None, library_root=None):
    paths = DEFAULT_BUNDLES if bundles is None else {alias: (None, path, None) for alias, path in bundles.items()}
    verified: dict[str, RegisteredBundle] = {}
    readers = Counter()
    guard = Lock()
    writer = Lock()
    library = None
    retired = set()
    failures = (OSError, ValueError, TypeError, KeyError, sqlite3.Error, ImportError, MemoryError, RuntimeError, IndexError)

    def activate(key):
        entry = register(collections.active_path(library, key), library=library, key=key)
        with guard:
            verified["u_" + key] = entry

    @asynccontextmanager
    async def lifespan(api):
        nonlocal library
        verified.clear()
        retired.clear()
        for alias, (dataset, preferred, fallback) in paths.items():
            for directory in (preferred, fallback):
                if directory is None or not directory.exists():
                    continue
                try:
                    verified[alias] = register(directory, dataset, directory == preferred)
                    break
                except dense.RetiredEncoder:
                    retired.add(alias)
                    logging.warning("Skipping %s. %s", alias, MIGRATION_REQUIRED)
                    break
                except failures as exc:
                    logging.warning("Skipping %s for %s (%s)", directory.name, alias, type(exc).__name__)
        owner = catalog_db.catalog(library_root) if library_root else nullcontext()
        with owner as library:
            for state in library.collections() if library else ():
                if state["model"] in RETIRED_ENCODERS:
                    retired.add("u_" + state["id"])
                elif state["status"] == "ready":
                    try:
                        activate(state["id"])
                    except dense.RetiredEncoder:
                        retired.add("u_" + state["id"])
                    except failures:
                        collections.fail(library, state["id"], collections.VERIFICATION_FAILED)
            try:
                yield
            finally:
                verified.clear()
                library = None

    api = APIRouter(lifespan=lifespan)

    def summary(state, *, details=False):
        key = state["id"]
        alias = "u_" + key
        entry = verified.get(alias)
        if alias in retired:
            state = dict(state, status="retired", last_error=MIGRATION_REQUIRED)
        if state["status"] == "ready" and (not entry or not entry.ready()):
            state = dict(state, status="failed", active_digest=None, last_error="Build changed. Rebuild to verify.")
            entry = None
        capabilities = entry.capabilities() if entry else dict(modes=[], dense_backends=[])
        if entry and not state["last_error"] and (reason := entry.vector_problem()):
            state = dict(state, last_error="Lexical search only. " + reason[1])
        result = dict(state, read_only=alias in retired, bundle_alias=alias, pending=library.pending(key), **capabilities,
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
        entry = verified.get(key)
        ready = entry and entry.ready()
        return dict(id=key, bundle_alias=key, read_only=True, name=key, status="ready" if ready else "unavailable",
                    last_error=MIGRATION_REQUIRED if key in retired else None,
                    preset="native", model=entry.manifest.get("dense", {}).get("encoder", {}).get("key", "lexical")
                    if ready else None, member_count=entry.manifest["document_count"] if ready else 0,
                    passage_count=entry.manifest["passage_count"] if ready else 0,
                    active_digest=entry.manifest["bundle_id"] if ready else None,
                    **(entry.capabilities() if ready else dict(modes=[], dense_backends=[])),
                    members=entry.papers if ready else [])

    def inspect_member(request, state, document):
        key = state["id"]
        if state["status"] != "ready":
            inspection = docling_parser.inspect_document(library, key, document)
            return dict(inspection=inspection, bundle_id=None, children=[])
        entry = verified.get("u_" + key)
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
        if not writer.acquire(blocking=False):
            return error(request, "busy", 409, "Another library operation is in progress.")
        alias = "u_" + key
        old = None
        try:
            if action == "list":
                return ([summary(row) for row in library.collections()] if library else []) + [
                    benchmark(name) for name in paths]
            if action == "detail" and key in paths:
                return benchmark(key)
            if library is None or key in paths:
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
            if alias in retired:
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
            with guard:
                if readers[alias]:
                    return error(request, "busy", 409, "Collection is in use.")
                old = verified.pop(alias, None)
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
                        with guard:
                            verified[alias] = old
                return dict(result, cleanup_pending=collections.retire(library))
            if action == "build":
                collections.build(library, key, model=options.model, preset=options.preset,
                                  chunk_profile=options.chunk_profile)
            activate(key)
            return dict(summary(library.collection(key), details=True), bundle_id=verified[alias].manifest["bundle_id"],
                        cleanup_pending=collections.retire(library))
        except (ingest_papers.AcquisitionError, *failures) as exc:
            if action == "source":
                return error(request, "not_found", 404, "Source unavailable.")
            code, message = collections.diagnosis(exc)
            if action == "build" and library is not None:
                # Restore only a still-registered, unchanged source. A committed digest survives
                # an error formatting the response or opening a transient service connection.
                state = library.collection(key)
                if state["status"] == "ready":
                    if old and old.ready() and old.manifest["bundle_id"] == state["active_digest"]:
                        with guard:
                            verified[alias] = old
                    elif alias not in verified:
                        try:
                            activate(key)
                        except failures:
                            logging.warning("Published snapshot unavailable. Verify and restart.")
            if action == "remove":
                return error(request, "cleanup_failed", 503, "Check membership and retry pending library cleanup.")
            status = {"too_large": 413, "invalid_document": 422, "stale_bundle": 409}.get(code, 503)
            return error(request, code, status, message)
        finally:
            writer.release()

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
                for alias, entry in verified.copy().items() if entry.ready()]

    @api.get("/search/healthz")
    def health(response: Response, query: Annotated[HealthQuery, Query()]):
        entries = verified.copy()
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
        if alias in retired:
            return error(request, "retired_encoder", 409, MIGRATION_REQUIRED)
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
            return error(request, "stale_bundle", 409 if config.expected_bundle_id else 503,
                         "The index changed. Refresh the catalog and verify the build.")
        needs_vectors = config.mode != "lexical" or config.mmr_lambda is not None
        if needs_vectors and (problem := entry.vector_problem()):
            code, message = problem
            return error(request, code, 422 if code == "unsupported_backend" else 503, message)
        try:
            # All SQLite operations, including close, run on this synchronous worker.
            with read_database(entry.directory) as db:
                # Reject a directory swap between the first stamp check and opening SQLite.
                if not entry.ready():
                    return error(request, "stale_bundle", 409, "The index changed. Refresh the catalog.")
                index = SearchIndex(db, entry.manifest, entry.rows)
                rewrite = rewriting.Rewrite(requested=False, effective_query=config.query)
                verification_ms = 0
                if config.rewrite:
                    resolved = retrieval.resolve_settings(db, config.mode, config.k, config.rerank, config.dense_backend,
                                                          config.component_depth, config.rrf_constant, config.document_ids)
                    config = config.model_copy(update=resolved)
                    if config.reuse:
                        rewrite = config.reuse
                        expected = rewriting.signature(config, entry.manifest["bundle_id"], rewrite)
                        if not hmac.compare_digest(rewrite.signature or "", expected):
                            return error(request, "invalid_reuse", 422, "Search again before requesting an answer.")
                    else:
                        if needs_vectors:
                            preflight = perf_counter()
                            qdrant_index.verify(index, full=False)
                            verification_ms = (perf_counter() - preflight) * 1000
                        check_original(config, entry)
                        if not entry.ready():
                            return error(request, "stale_bundle", 409, "The index changed. Refresh the catalog.")
                        rewrite = rewriting.rewrite(config.query)

                def retrieve(query):
                    return search_with_context(
                        index, query, context_tokens=config.context_tokens, expansion=config.expansion,
                        mmr_lambda=config.mmr_lambda, mode=config.mode, top_k=config.k, document_ids=config.document_ids,
                        component_depth=config.component_depth, rrf_constant=config.rrf_constant,
                        dense_backend=config.dense_backend, rerank=config.rerank)

                started = perf_counter()
                try:
                    ranked = retrieve(rewrite.effective_query)
                except (dense.InputTooLong, reranker.PairTooLong) as exc:
                    if not rewrite.applied or config.reuse:
                        raise
                    reason = "input_too_long" if isinstance(exc, dense.InputTooLong) else "pair_too_long"
                    rewrite = rewrite.model_copy(update=dict(effective_query=config.query, status="fallback",
                                                             applied=False, reason=reason))
                    failed_ms = (perf_counter() - started) * 1000
                    ranked = retrieve(config.query)
                    ranked["retrieval_ms"] += failed_ms
                if config.generate and needs_vectors:
                    # Packing can outlive a service or ownership change. Check before sharing evidence.
                    checked = perf_counter()
                    qdrant_index.verify(index, full=False)
                    verification_ms += (perf_counter() - checked) * 1000
                if verification_ms:
                    ranked["timings_ms"]["verification"] += verification_ms
                    ranked["retrieval_ms"] += verification_ms
        except reranker.PairTooLong:
            return error(request, "pair_too_long", 422, f"Query and passage exceed {reranker.SPEC['max_wordpieces']} tokens. "
                         "Shorten the query or disable reranking.")
        except reranker.Unavailable:
            return error(request, "reranker_unavailable", 503,
                         "Check the local MiniLM cross-encoder or turn off reranking.")
        except qdrant_index.Unavailable as exc:
            code, message = collections.diagnosis(exc)
            return error(request, code, 503, message)
        except dense.InputTooLong:
            return error(request, "input_too_long", 422, "Shorten the query to fit the encoder limit.")
        except (dense.EncoderUnavailable, MemoryError) as exc:
            code, message = collections.diagnosis(exc)
            return error(request, code, 503, message)
        except (sqlite3.Error, OSError):
            return error(request, "index_unavailable", 503, "The search index could not be read. Verify and restart.")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            if isinstance(exc, ValueError) and str(exc).startswith((
                    "invalid document ID", "unknown document ID", "component depth", "fusion settings")):
                return error(request, "invalid_request", 422, "Check document IDs, component depth and RRF settings.")
            return error(request, "evidence_unavailable", 503, "Cannot verify evidence. Check the index and rebuild.")
        if not entry.ready() or ranked["bundle_id"] != entry.manifest["bundle_id"]:
            return error(request, "stale_bundle", 409, "The index changed. Refresh the catalog.")
        settings = {name: ranked[name] for name in ("document_ids", "dense_backend", "component_depth", "rrf_constant")}
        config = config.model_copy(update=settings)
        if config.rewrite:
            rewrite.signature = rewriting.signature(config, ranked["bundle_id"], rewrite)
        answer = answers.generate(config.query, ranked["context"]) if config.generate else None
        if config.generate and not entry.ready():
            return error(request, "stale_bundle", 409, "The index changed. Refresh the catalog.")
        return SearchResult(rewrite=rewrite, answer=answer, mmr=ranked["mmr"], qdrant=ranked["qdrant"], reranker=ranked["reranker"],
                            branches=ranked["branches"], timings_ms=ranked["timings_ms"],
                            encoder=ranked["encoder"], query_truncated=ranked["query_truncated"],
                            request_id=request.state.request_id, bundle_id=ranked["bundle_id"],
                            dataset_id=ranked["dataset_id"], results=ranked["results"],
                            config=config, context=ranked["context"],
                            retrieval_ms=ranked["retrieval_ms"], packing_ms=ranked["packing_ms"])

    return api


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
        logging.getLogger(__name__).info("search request_id=%s status=%d elapsed_ms=%.2f",
                                         request.state.request_id, response.status_code,
                                         (perf_counter() - start) * 1000)
    return response
