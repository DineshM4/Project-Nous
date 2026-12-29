"""Rank passages for the Lab, CLI and benchmarks. HTTP routes live in backend.api.search."""

import json
import sqlite3
from time import perf_counter
from typing import Literal

from . import dense, qdrant_index, reranker
from .indexing import SearchIndex, lexical_query


MMRRelevance = Literal["cosine", "cross_encoder"]
DEFAULT_TOP_K = 10
MIN_RERANK_POOL = 20
MAX_TOP_K = 50
MAX_QUERY_LENGTH = 1024
MAX_DOCUMENTS = 100
MAX_DEPTH = 100
MAX_RRF_CONSTANT = 1000
MODES = ("lexical", "dense", "hybrid")
RRF_CONSTANT = 60


class InvalidSettings(ValueError):
    """A request violates a search constraint."""


def lexical_hits(db: sqlite3.Connection, query: str, limit: int, document_ids) -> list[tuple[str, float]]:
    # FTS5 uses corpus-wide term statistics and gives better matches lower scores.
    expression = lexical_query(query)
    if not expression:
        return []
    params = [expression]
    condition = ""
    if document_ids is not None:
        placeholders = ",".join("?" for _ in document_ids)
        condition = f"AND b.document_id IN ({placeholders})"
        params.extend(document_ids)
    return db.execute(f"""
        SELECT b.passage_id, -bm25(chunks_fts) AS score
        FROM chunks_fts JOIN chunks AS b ON b.rowid = chunks_fts.rowid
        WHERE chunks_fts MATCH ? {condition}
        ORDER BY score DESC, b.passage_id ASC LIMIT ?
    """, (*params, limit)).fetchall()


def _fuse(lexical, dense, constant=RRF_CONSTANT):
    """Return the ranking and the same per-rank weights used to explain it."""
    depth = max(len(lexical), len(dense))
    contributions = {rank: 1 / (constant + rank) for rank in range(1, depth + 1)}
    lexical_ranks = {key: rank for rank, (key, _) in enumerate(lexical, 1)}
    dense_ranks = {key: rank for rank, (key, _) in enumerate(dense, 1)}
    candidates = []
    for key in lexical_ranks.keys() | dense_ranks.keys():
        left, right = lexical_ranks.get(key), dense_ranks.get(key)
        if left is not None and right is not None:
            # Combine 1/a + 1/b before rounding so equal fractions tie by passage ID.
            a, b = constant + left, constant + right
            score = (a + b) / (a * b)
        else:
            score = contributions[left if left is not None else right]
        candidates.append((key, score))
    candidates.sort(key=lambda hit: (-hit[1], hit[0]))
    return candidates, contributions


def supports_backend(mode: str, backend: str | None) -> bool:
    return backend is None or (mode in ("dense", "hybrid") and backend in qdrant_index.BACKENDS)


def _document_filter(db: sqlite3.Connection, document_ids) -> list[str] | None:
    """Both branches use the same eligible documents before their respective cutoffs."""
    if document_ids is None:
        return None
    if not isinstance(document_ids, (list, tuple)) or not 1 <= len(document_ids) <= MAX_DOCUMENTS:
        raise InvalidSettings(f"select between 1 and {MAX_DOCUMENTS} document IDs")
    if any(not isinstance(key, str) or not key.strip() for key in document_ids):
        raise InvalidSettings("invalid document ID")
    selected = sorted(set(document_ids))
    placeholders = ",".join("?" for _ in selected)
    found = db.execute(f"SELECT count(*) FROM documents WHERE document_id IN ({placeholders})", selected)
    if found.fetchone()[0] != len(selected):
        raise InvalidSettings("unknown document ID in filter")
    return selected


def _dense_hits(index: SearchIndex, vector, depth: int, document_ids: list[str] | None, backend: str):
    ef = qdrant_index.SEARCH_EF if backend == "qdrant" else None
    hits = qdrant_index.query(index, vector, depth, document_ids, ef=ef)
    return hits, {"collection": index.qdrant_collection, "exact": ef is None, "ef": ef}


def _fetch_passages(db: sqlite3.Connection, hits: list[tuple[str, float]], dataset_id: str) -> list[dict]:
    """Fetch canonical text once, then restore rank order because SQL IN is unordered."""
    if not hits:
        return []
    keys = [key for key, _ in hits]
    placeholders = ",".join("?" for _ in keys)
    rows = db.execute(f"""
        SELECT c.passage_id,c.document_id,c.text,c.content_sha256,d.metadata,d.inspection
        FROM chunks c JOIN documents d USING(document_id) WHERE passage_id IN ({placeholders})
    """, keys)
    records = {key: (doc, text, sha, json.loads(metadata), header) for key, doc, text, sha, metadata, header in rows}
    locations = db.execute(f"""
        SELECT s.passage_id,s.position,s.element_id,s.start,s.end,l.location
        FROM chunk_spans s JOIN locations l USING(element_id)
        WHERE s.passage_id IN ({placeholders}) ORDER BY s.passage_id,s.position,l.position
    """, keys)
    spans = {key: [] for key in keys}
    for key, pos, eid, a, b, loc in locations:
        if pos == len(spans[key]):
            spans[key].append(dict(element_id=eid, start=a, end=b, locations=[]))
        spans[key][pos]["locations"].append(json.loads(loc))
    results = []
    for rank, (key, score) in enumerate(hits, 1):
        doc, text, sha, metadata, header = records[key]
        if header:
            loc = dict(kind="pdf_slices", revision=json.loads(header)["sha256"], spans=spans[key])
        else:
            span, = spans[key]
            loc, = span["locations"]
            if span["element_id"] != key:
                loc.update(element_id=span["element_id"], element_range=[span["start"], span["end"]])
        results.append(dict(metadata, passage_id=key, document_id=doc, text=text, locator=loc,
                            content_sha256=sha, dataset_id=dataset_id, rank=rank, score=score))
    return results


def mmr_order(matrix, vector, hits, weight, *, limit=None, relevance: MMRRelevance = "cosine"):
    """Greedy selection from a bounded pool. Ties retain the original rank."""
    keys = [h["passage_id"] for h in hits]
    if not keys:
        return []
    if relevance == "cross_encoder":
        # Rescale raw logits within the shortlist. Equal scores leave only the redundancy penalty.
        scores = [hit["score"] for hit in hits]
        low, high = min(scores), max(scores)
        values = [(score - low) / (high - low) for score in scores] if high > low else [0.] * len(scores)
    else:
        values = matrix @ vector[0]
    similarity = matrix @ matrix.T
    remaining = list(range(len(keys)))
    selected = []
    while remaining and (limit is None or len(selected) < limit):
        def gain(i):
            penalty = max((float(similarity[i, j]) for j in selected), default=0.)
            return weight * float(values[i]) - (1 - weight) * penalty

        best = max(remaining, key=gain)
        selected.append(best)
        remaining.remove(best)
    return [keys[i] for i in selected]


def candidate_pool(top_k, rerank):
    return max(top_k, MIN_RERANK_POOL) if rerank else top_k


def resolve_settings(db, mode, top_k, rerank, dense_backend, component_depth, rrf_constant, document_ids,
                     *, mmr_lambda=None, mmr_pool=None, mmr_relevance="cosine"):
    """Also validate filters and resolve defaults before an optional external rewrite."""
    pool = candidate_pool(top_k, rerank)
    if mmr_relevance != "cosine" and (mmr_relevance != "cross_encoder" or mmr_pool is None):
        raise InvalidSettings("cross-encoder relevance requires an MMR pool")
    if mmr_pool is not None:
        if mode != "hybrid" or not rerank or mmr_lambda is None:
            raise InvalidSettings("an MMR pool requires hybrid search, reranking and an MMR weight")
        if type(mmr_pool) is not int or not top_k < mmr_pool <= pool:
            raise InvalidSettings(f"MMR pool must be greater than k and at most {pool}")
    if mode != "lexical" and dense_backend is None:
        dense_backend = "qdrant-exact"
    if mode == "hybrid":
        component_depth = max(top_k, 20) if component_depth is None else component_depth
        rrf_constant = RRF_CONSTANT if rrf_constant is None else rrf_constant
        if type(component_depth) is not int or not pool <= component_depth <= MAX_DEPTH:
            raise InvalidSettings(f"component depth must be between {pool} and {MAX_DEPTH}")
        if type(rrf_constant) is not int or not 1 <= rrf_constant <= MAX_RRF_CONSTANT:
            raise InvalidSettings(f"RRF constant must be between 1 and {MAX_RRF_CONSTANT}")
    elif component_depth is not None or rrf_constant is not None:
        raise InvalidSettings("fusion settings require hybrid mode")
    return dict(dense_backend=dense_backend, component_depth=component_depth, rrf_constant=rrf_constant,
                document_ids=_document_filter(db, document_ids))


def search(index: SearchIndex, query: str, *, top_k: int = DEFAULT_TOP_K,
           document_ids: list[str] | tuple[str, ...] | None = None, mode: str = "lexical",
           component_depth: int | None = None, rrf_constant: int | None = None,
           dense_backend: str | None = None, rerank: bool = False, mmr_lambda: float | None = None,
           mmr_pool: int | None = None, mmr_relevance: MMRRelevance = "cosine", _resolved=None) -> dict:
    """Rank a verified snapshot once and hydrate one ordered pool before the final cutoff."""
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= MAX_QUERY_LENGTH:
        raise ValueError(f"query must contain 1 to {MAX_QUERY_LENGTH} characters")
    if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between 1 and {MAX_TOP_K}")
    if type(rerank) is not bool:
        raise ValueError("rerank must be a boolean")
    if mmr_lambda is not None and (index.dense is None or type(mmr_lambda) not in (int, float)
                                   or not 0 <= mmr_lambda <= 1):
        raise ValueError("MMR requires compatible vectors and a weight between 0 and 1")
    pool = candidate_pool(top_k, rerank)
    if mode not in MODES or (mode != "lexical" and index.dense is None):
        raise ValueError("mode unavailable for this index")
    if dense_backend == "numpy":
        raise ValueError("incompatible dense backend. Migrate to Qdrant and choose qdrant-exact.")
    if not supports_backend(mode, dense_backend):
        raise ValueError("incompatible dense backend")
    # Reuse preflight only within the same request and database snapshot.
    settings = _resolved
    if settings is None:
        settings = resolve_settings(index.db, mode, top_k, rerank, dense_backend,
                                    component_depth, rrf_constant, document_ids,
                                    mmr_lambda=mmr_lambda, mmr_pool=mmr_pool, mmr_relevance=mmr_relevance)
    dense_backend, document_ids = settings["dense_backend"], settings["document_ids"]
    component_depth, rrf_constant = settings["component_depth"], settings["rrf_constant"]
    dataset_id = index.manifest["source"]["dataset_id"]
    query = query.strip()
    depth = component_depth or pool
    timings, branches = {}, {}
    qdrant_trace = None
    if mode != "dense":
        start = perf_counter()
        branches["lexical"] = lexical_hits(index.db, query, depth, document_ids)
        timings["lexical"] = (perf_counter() - start) * 1000
    if mode != "lexical" or mmr_lambda is not None:
        start = perf_counter()
        qdrant_index.verify(index, full=False)
        timings["verification"] = (perf_counter() - start) * 1000
        start = perf_counter()
        vector = dense.encode([query], query=True, contract=index.manifest["dense"]["encoder"])
        timings["encoding"] = (perf_counter() - start) * 1000
    if mode != "lexical":
        start = perf_counter()
        branches["dense"], qdrant_trace = _dense_hits(index, vector, depth, document_ids, dense_backend)
        timings["dense"] = (perf_counter() - start) * 1000
    contributions = {}
    if mode == "hybrid":
        start = perf_counter()
        fused, contributions = _fuse(branches["lexical"], branches["dense"], rrf_constant)
        hits = fused[:pool]
        timings["fusion"] = (perf_counter() - start) * 1000
    else:
        hits = branches[mode]
    trace = {}
    for branch, candidates in branches.items():
        trace[branch] = [
            {"passage_id": key, "rank": rank, "score": score, "contribution": contributions.get(rank)}
            for rank, (key, score) in enumerate(candidates, 1)
        ]

    start = perf_counter()
    results = _fetch_passages(index.db, hits, dataset_id)
    timings["fetch"] = (perf_counter() - start) * 1000
    rerank_trace = None
    if rerank:
        start = perf_counter()
        results, rerank_trace = reranker.reorder(query, results, pool)
        timings["rerank"] = (perf_counter() - start) * 1000
    mmr = None
    if mmr_lambda is not None:
        start = perf_counter()
        candidates = results[:mmr_pool or top_k]
        matrix = qdrant_index.candidates(index, candidates)
        timings["mmr_fetch"] = (perf_counter() - start) * 1000
        start = perf_counter()
        mmr = mmr_order(matrix, vector, candidates, mmr_lambda, limit=top_k, relevance=mmr_relevance)
        if mmr_pool is not None:
            # Preserve reranker movements and logits. Only final ranks follow MMR.
            by_id = {hit["passage_id"]: hit for hit in candidates}
            results = [dict(by_id[key], rank=rank) for rank, key in enumerate(mmr, 1)]
        timings["mmr"] = (perf_counter() - start) * 1000
    if "verification" in timings:
        # The owner or exact count may have changed during inference or reranking.
        start = perf_counter()
        qdrant_index.verify(index, full=False)
        timings["verification"] += (perf_counter() - start) * 1000
    return {"bundle_id": index.manifest["bundle_id"], "dataset_id": dataset_id,
            "mmr": mmr, "mmr_lambda": mmr_lambda, "mmr_pool": mmr_pool, "mmr_relevance": mmr_relevance,
            "component_depth": component_depth, "rrf_constant": rrf_constant,
            "dense_backend": dense_backend, "qdrant": qdrant_trace,
            "encoder": index.manifest["dense"]["encoder"] if "encoding" in timings else None,
            "branches": trace, "timings_ms": timings, "query_truncated": False,
            "query": query, "mode": mode, "top_k": top_k, "document_ids": document_ids,
            "reranker": rerank_trace, "results": results[:top_k]}
