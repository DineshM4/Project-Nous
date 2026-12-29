"""Run a search against one registered build, including optional rewrite and answer steps."""

import hmac
import logging
import sqlite3
from time import perf_counter

from . import answers, collections, dense, qdrant_index, reranker, retrieval, rewriting, token_windows
from .api.schemas import SearchRequest, SearchResult
from .context import search_with_context
from .indexing import SearchIndex, read_database
from .registry import RegisteredBundle


class SearchFailure(Exception):
    """An expected failure with a stable code and a client-safe message."""

    def __init__(self, code: str, status: int, message: str):
        super().__init__(message)
        self.code = code
        self.status = status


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


def execute(config: SearchRequest, request_id: str, entry: RegisteredBundle) -> SearchResult:
    if (config.expected_bundle_id is not None and config.expected_bundle_id != entry.manifest["bundle_id"]):
        raise SearchFailure("stale_bundle", 409, "Refresh the catalog and retry.")
    if not entry.ready():
        raise SearchFailure("stale_bundle", 409 if config.expected_bundle_id else 503,
                            "The index changed. Refresh the catalog and verify the build.")
    needs_vectors = config.mode != "lexical" or config.mmr_lambda is not None
    if needs_vectors and (problem := entry.vector_problem()):
        code, message = problem
        raise SearchFailure(code, 422 if code == "unsupported_backend" else 503, message)
    try:
        # All SQLite operations, including close, run on this synchronous worker.
        with read_database(entry.directory) as db:
            # Reject a directory swap between the first stamp check and opening SQLite.
            if not entry.ready():
                raise SearchFailure("stale_bundle", 409, "The index changed. Refresh the catalog.")
            index = SearchIndex(db, entry.manifest, entry.rows)
            rewrite = rewriting.Rewrite(requested=False, effective_query=config.query)
            verification_ms = 0
            resolved = None
            if config.rewrite:
                resolved = retrieval.resolve_settings(db, config.mode, config.k, config.rerank, config.dense_backend,
                                                      config.component_depth, config.rrf_constant, config.document_ids,
                                                      mmr_lambda=config.mmr_lambda, mmr_pool=config.mmr_pool,
                                                      mmr_relevance=config.mmr_relevance)
                config = config.model_copy(update=resolved)
                if config.reuse:
                    rewrite = config.reuse
                    expected = rewriting.signature(config, entry.manifest["bundle_id"], rewrite)
                    if not hmac.compare_digest(rewrite.signature or "", expected):
                        raise SearchFailure("invalid_reuse", 422, "Search again before requesting an answer.")
                else:
                    if needs_vectors:
                        preflight = perf_counter()
                        qdrant_index.verify(index, full=False)
                        verification_ms = (perf_counter() - preflight) * 1000
                    check_original(config, entry)
                    if not entry.ready():
                        raise SearchFailure("stale_bundle", 409, "The index changed. Refresh the catalog.")
                    rewrite = rewriting.rewrite(config.query)

            def retrieve(query):
                return search_with_context(
                    index, query, context_tokens=config.context_tokens, expansion=config.expansion,
                    mmr_lambda=config.mmr_lambda, mmr_pool=config.mmr_pool,
                    mmr_relevance=config.mmr_relevance, mode=config.mode, top_k=config.k, document_ids=config.document_ids,
                    component_depth=config.component_depth, rrf_constant=config.rrf_constant,
                    dense_backend=config.dense_backend, rerank=config.rerank, _resolved=resolved)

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
        raise SearchFailure("pair_too_long", 422, f"Query and passage exceed {reranker.SPEC['max_wordpieces']} tokens. "
                            "Shorten the query or disable reranking.")
    except reranker.Unavailable:
        raise SearchFailure("reranker_unavailable", 503,
                            "Check the local MiniLM cross-encoder or turn off reranking.")
    except qdrant_index.Unavailable as exc:
        code, message = collections.diagnosis(exc)
        raise SearchFailure(code, 503, message)
    except dense.InputTooLong:
        raise SearchFailure("input_too_long", 422, "Shorten the query to fit the encoder limit.")
    except (dense.EncoderUnavailable, MemoryError) as exc:
        code, message = collections.diagnosis(exc)
        raise SearchFailure(code, 503, message)
    except (sqlite3.Error, OSError):
        raise SearchFailure("index_unavailable", 503, "The search index could not be read. Verify and restart.")
    except retrieval.InvalidSettings:
        raise SearchFailure("invalid_request", 422, "Check document IDs, component depth, RRF and MMR settings.")
    except (KeyError, IndexError, TypeError) as exc:
        logging.error("Unexpected search failure (%s)", type(exc).__name__)
        raise SearchFailure("service_unavailable", 500, "Search failed. Check the server logs.") from exc
    except ValueError:
        raise SearchFailure("evidence_unavailable", 503, "Cannot verify evidence. Check the index and rebuild.")
    if not entry.ready() or ranked["bundle_id"] != entry.manifest["bundle_id"]:
        raise SearchFailure("stale_bundle", 409, "The index changed. Refresh the catalog.")
    settings = {name: ranked[name] for name in ("document_ids", "dense_backend", "component_depth", "rrf_constant")}
    config = config.model_copy(update=settings)
    if config.rewrite:
        rewrite.signature = rewriting.signature(config, ranked["bundle_id"], rewrite)
    answer = answers.generate(config.query, ranked["context"]) if config.generate else None
    if config.generate and not entry.ready():
        raise SearchFailure("stale_bundle", 409, "The index changed. Refresh the catalog.")
    return SearchResult(rewrite=rewrite, answer=answer, mmr=ranked["mmr"], qdrant=ranked["qdrant"], reranker=ranked["reranker"],
                        branches=ranked["branches"], timings_ms=ranked["timings_ms"],
                        encoder=ranked["encoder"], query_truncated=ranked["query_truncated"],
                        request_id=request_id, bundle_id=ranked["bundle_id"],
                        dataset_id=ranked["dataset_id"], results=ranked["results"],
                        config=config, context=ranked["context"],
                        retrieval_ms=ranked["retrieval_ms"], packing_ms=ranked["packing_ms"])
