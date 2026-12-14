"""Rank passages for the Lab, CLI and benchmarks. HTTP routes live in backend.search."""

import argparse
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from . import dense as minilm, qdrant_index
from .embeddings import QUERIES
from .indexing import Index, lexical_query, open_index
from .lexical_index import LexicalIndex, open_lexical


MODES = ("lexical", "dense", "hybrid")
MAX_HITS = 5
RRF_DEPTH = 10
RRF_CONSTANT = 60


@dataclass(frozen=True)
class Candidate:
    block_id: str
    score: float
    lexical_rank: int | None = None
    dense_rank: int | None = None


def lexical_hits(db: sqlite3.Connection, query: str, limit: int, document_ids) -> list[tuple[str, float]]:
    # FTS5 uses corpus-wide term statistics and gives better matches lower scores.
    expression = lexical_query(query)
    if not expression:
        return []
    params = [expression]
    condition = ""
    if document_ids is not None:
        placeholders = ",".join("?" for _ in document_ids)
        condition = f"AND b.paper_version_id IN ({placeholders})"
        params.extend(document_ids)
    return db.execute(f"""
        SELECT b.block_id, -bm25(blocks_fts) AS score
        FROM blocks_fts JOIN blocks AS b ON b.rowid = blocks_fts.rowid
        WHERE blocks_fts MATCH ? {condition}
        ORDER BY score DESC, b.block_id ASC LIMIT ?
    """, (*params, limit)).fetchall()


def _fuse(lexical, dense, constant=RRF_CONSTANT):
    """Return the ranking and the same per-rank weights used to explain it."""
    depth = max(len(lexical), len(dense))
    contributions = {rank: 1 / (constant + rank) for rank in range(1, depth + 1)}
    lexical_ranks = {key: rank for rank, (key, _) in enumerate(lexical, 1)}
    dense_ranks = {key: rank for rank, (key, _) in enumerate(dense, 1)}
    candidates = []
    for key in lexical_ranks.keys() | dense_ranks.keys():
        ranks = lexical_ranks.get(key), dense_ranks.get(key)
        score = sum(contributions[rank] for rank in ranks if rank is not None)
        candidates.append(Candidate(key, score, *ranks))
    candidates.sort(key=lambda c: (-c.score, c.block_id))
    return candidates, contributions


# V2 searches accept arbitrary queries and optional document filters.

def supports_backend(mode: str, backend: str | None) -> bool:
    return backend is None or (mode in ("dense", "hybrid") and backend in qdrant_index.BACKENDS)


def _document_filter(db: sqlite3.Connection, document_ids) -> list[str] | None:
    """Both branches use the same eligible documents before their respective cutoffs."""
    if document_ids is None:
        return None
    if not isinstance(document_ids, (list, tuple)) or not 1 <= len(document_ids) <= 100:
        raise ValueError("select between 1 and 100 document IDs")
    if any(not isinstance(key, str) or not key.strip() for key in document_ids):
        raise ValueError("invalid document ID")
    selected = sorted(set(document_ids))
    placeholders = ",".join("?" for _ in selected)
    found = db.execute(f"SELECT count(*) FROM papers WHERE paper_version_id IN ({placeholders})", selected)
    if found.fetchone()[0] != len(selected):
        raise ValueError("unknown document ID in filter")
    return selected


def _dense_hits(index: LexicalIndex, vector, depth: int, document_ids: list[str] | None, backend: str):
    if backend == "numpy":
        # NumPy selects passage rows. Qdrant filters by the parent document ID.
        allowed = None
        if document_ids is not None:
            placeholders = ",".join("?" for _ in document_ids)
            rows = index.db.execute(
                f"SELECT block_id FROM blocks WHERE paper_version_id IN ({placeholders})", document_ids)
            allowed = [key for key, in rows]
        return index.dense.nearest(vector, depth, allowed), None

    with qdrant_index.published(index.manifest) as (service, publication):
        collection = publication["collection"]
        ef = qdrant_index.SEARCH_EF if backend == "qdrant" else None
        hits = qdrant_index.query(service, collection, index, vector, depth, document_ids, ef=ef)
    return hits, {"collection": collection, "exact": ef is None, "ef": ef}


def _fetch_passages(db: sqlite3.Connection, hits: list[tuple[str, float]], dataset_id: str) -> list[dict]:
    """Fetch canonical text once, then restore rank order because SQL IN is unordered."""
    if not hits:
        return []
    keys = [key for key, _ in hits]
    placeholders = ",".join("?" for _ in keys)
    rows = db.execute(f"""
        SELECT b.block_id, b.canonical, p.metadata FROM blocks b
        JOIN papers p USING (paper_version_id) WHERE b.block_id IN ({placeholders})
    """, keys)
    records = {key: (json.loads(record), json.loads(metadata)) for key, record, metadata in rows}
    results = []
    for rank, (key, score) in enumerate(hits, 1):
        record, metadata = records[key]
        results.append({**metadata, **record, "dataset_id": dataset_id, "rank": rank, "score": score})
    return results


def search(index: LexicalIndex, query: str, *, top_k: int = 10,
           document_ids: list[str] | tuple[str, ...] | None = None, mode: str = "lexical",
           component_depth: int | None = None, rrf_constant: int | None = None,
           dense_backend: str | None = None) -> dict:
    """Rank a v2 snapshot once and hydrate only the final unique hits."""
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 1024:
        raise ValueError("query must contain 1 to 1024 characters")
    if type(top_k) is not int or not 1 <= top_k <= 50:
        raise ValueError("top_k must be an integer between 1 and 50")
    if mode not in MODES or (mode != "lexical" and index.dense is None):
        raise ValueError("mode unavailable for this index")
    if not supports_backend(mode, dense_backend):
        raise ValueError("incompatible dense backend")
    if mode != "lexical" and dense_backend is None:
        dense_backend = "numpy"
    if mode == "hybrid":
        component_depth = max(top_k, 20) if component_depth is None else component_depth
        rrf_constant = RRF_CONSTANT if rrf_constant is None else rrf_constant
        if type(component_depth) is not int or not top_k <= component_depth <= 100:
            raise ValueError("component depth must be between k and 100")
        if type(rrf_constant) is not int or not 1 <= rrf_constant <= 1000:
            raise ValueError("RRF constant must be between 1 and 1000")
    elif component_depth is not None or rrf_constant is not None:
        raise ValueError("fusion settings require hybrid mode")
    document_ids = _document_filter(index.db, document_ids)
    dataset_id = index.manifest["source"]["dataset_id"]
    query = query.strip()
    depth = component_depth or top_k
    timings, branches = {}, {}
    qdrant_trace = None
    truncated = False
    if mode != "dense":
        start = perf_counter()
        branches["lexical"] = lexical_hits(index.db, query, depth, document_ids)
        timings["lexical"] = (perf_counter() - start) * 1000
    if mode != "lexical":
        start = perf_counter()
        vector, count = minilm.encode([query], query=True)
        truncated = bool(count)
        timings["encoding"] = (perf_counter() - start) * 1000
        start = perf_counter()
        branches["dense"], qdrant_trace = _dense_hits(index, vector, depth, document_ids, dense_backend)
        timings["dense"] = (perf_counter() - start) * 1000
    contributions = {}
    if mode == "hybrid":
        start = perf_counter()
        fused, contributions = _fuse(branches["lexical"], branches["dense"], rrf_constant)
        hits = [(hit.block_id, hit.score) for hit in fused[:top_k]]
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
    return {"bundle_id": index.manifest["bundle_id"], "dataset_id": dataset_id,
            "component_depth": component_depth, "rrf_constant": rrf_constant,
            "dense_backend": dense_backend, "qdrant": qdrant_trace,
            "encoder": index.manifest["dense"]["encoder"] if mode != "lexical" else None,
            "branches": trace, "timings_ms": timings, "query_truncated": truncated,
            "query": query, "mode": mode, "top_k": top_k, "document_ids": document_ids, "results": results}


# V1 comparisons rank one paper for a fixed question.

def _fixed_dense_hits(index, paper_id, dimension, limit):
    positions = index.paper_rows[paper_id]
    if not positions:
        return []
    vectors = index.documents[positions]
    scores = vectors @ index.queries[dimension]
    ranked = zip((index.block_ids[i] for i in positions), scores.tolist(), strict=True)
    return sorted(ranked, key=lambda hit: (-hit[1], hit[0]))[:limit]


class UnknownPaper(ValueError):
    """The selected paper version is absent from the open index."""


def retrieve(index: Index, paper_id: str, dimension: str, mode: str, top_k: int = MAX_HITS):
    """Return a single ordered list. Index zero is rank one, including on standalone modes."""
    if mode not in MODES or dimension not in QUERIES:
        raise ValueError("unknown mode or dimension")
    if type(top_k) is not int or not 1 <= top_k <= MAX_HITS:
        raise ValueError(f"top_k must be an integer between 1 and {MAX_HITS}")
    if paper_id not in index.paper_rows:
        raise UnknownPaper(f"unknown paper version: {paper_id}")

    if mode == "lexical":
        hits = lexical_hits(index.db, QUERIES[dimension], top_k, [paper_id])
        return [Candidate(key, score, lexical_rank=i) for i, (key, score) in enumerate(hits, 1)]
    if mode == "dense":
        hits = _fixed_dense_hits(index, paper_id, dimension, top_k)
        return [Candidate(key, score, dense_rank=i) for i, (key, score) in enumerate(hits, 1)]

    lexical = lexical_hits(index.db, QUERIES[dimension], RRF_DEPTH, [paper_id])
    dense = _fixed_dense_hits(index, paper_id, dimension, RRF_DEPTH)
    fused, _ = _fuse(lexical, dense)
    return fused[:top_k]


def inspect(index, paper_id, dimension, mode, top_k):
    candidates = retrieve(index, paper_id, dimension, mode, top_k)
    trace = {
        "paper_version_id": paper_id, "dimension_id": dimension, "query": QUERIES[dimension],
        "mode": mode, "top_k": top_k, "candidates": [],
    }
    if mode == "hybrid":
        trace.update(rrf_constant=RRF_CONSTANT, component_depth=RRF_DEPTH)
    if candidates:
        keys = [hit.block_id for hit in candidates]
        placeholders = ", ".join("?" for _ in keys)
        records = dict(index.db.execute(
            f"SELECT block_id, canonical FROM blocks WHERE block_id IN ({placeholders})", keys
        ))
        trace["candidates"] = [
            {"rank": rank, **asdict(hit), "evidence": json.loads(records[hit.block_id])}
            for rank, hit in enumerate(candidates, 1)
        ]
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    search_cmd = commands.add_parser("search", help="search an immutable v2 bundle")
    search_cmd.add_argument("--bundle", type=Path, required=True)
    search_cmd.add_argument("--query", required=True)
    search_cmd.add_argument("--mode", choices=MODES, default="lexical")
    search_cmd.add_argument("--component-depth", type=int)
    search_cmd.add_argument("--rrf-constant", type=int)
    search_cmd.add_argument("--dense-backend", choices=qdrant_index.BACKENDS)
    search_cmd.add_argument("--top-k", type=int, default=10)
    search_cmd.add_argument("--context-bytes", type=int, default=3200)
    search_cmd.add_argument("--document-id", action="append", dest="document_ids", help="repeat to include more documents")
    inspect_cmd = commands.add_parser("inspect", help="inspect a fixed v1 paper question")
    inspect_cmd.add_argument("--bundle", type=Path, required=True)
    inspect_cmd.add_argument("--paper-id", required=True)
    inspect_cmd.add_argument("--dimension", choices=QUERIES, required=True)
    inspect_cmd.add_argument("--mode", choices=MODES, required=True)
    inspect_cmd.add_argument("--top-k", type=int, choices=range(1, MAX_HITS + 1), default=MAX_HITS)
    args = parser.parse_args()
    try:
        if args.command == "search":
            from .context import search_with_context

            with open_lexical(args.bundle) as index:
                trace = search_with_context(index, args.query, top_k=args.top_k, document_ids=args.document_ids,
                                            mode=args.mode, component_depth=args.component_depth,
                                            rrf_constant=args.rrf_constant, dense_backend=args.dense_backend,
                                            context_bytes=args.context_bytes)
                trace.update(request_id=uuid4().hex, context=trace["context"].model_dump(),
                             generation="not_run", citation_validation="not_run")
        else:
            with open_index(args.bundle) as index:
                trace = inspect(index, args.paper_id, args.dimension, args.mode, args.top_k)
    except (ValueError, KeyError, OSError, sqlite3.Error, minilm.EncoderUnavailable, qdrant_index.Unavailable) as error:
        parser.exit(1, f"Retrieval error: {error}\n")
    print(json.dumps(trace, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
