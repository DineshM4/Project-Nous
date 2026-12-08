"""Rank evidence for one pinned paper and one fixed comparison dimension."""

import argparse
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

from .embeddings import QUERIES
from .indexing import Index, lexical_query, open_index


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


def _lexical(index, paper_id, query, limit):
    # FTS5 uses corpus-wide term statistics and gives better matches lower scores.
    expression = lexical_query(query)
    if not expression:
        return []
    return index.db.execute("""
        SELECT b.block_id, -bm25(blocks_fts) AS score
        FROM blocks_fts JOIN blocks AS b ON b.rowid = blocks_fts.rowid
        WHERE b.paper_version_id = ? AND blocks_fts MATCH ?
        ORDER BY score DESC, b.block_id ASC LIMIT ?
    """, (paper_id, expression, limit)).fetchall()


def _dense(index, paper_id, dimension, limit):
    block_ids = [row[0] for row in index.db.execute(
        "SELECT block_id FROM blocks WHERE paper_version_id = ?", (paper_id,)
    )]
    if not block_ids:
        return []
    positions = {key: i for i, key in enumerate(index.block_ids)}
    vectors = index.documents[[positions[key] for key in block_ids]]
    scores = vectors @ index.queries[dimension]
    ranked = zip(block_ids, scores.tolist(), strict=True)
    return sorted(ranked, key=lambda hit: (-hit[1], hit[0]))[:limit]


def _fuse(lexical, dense):
    lexical_ranks = {key: rank for rank, (key, _) in enumerate(lexical, 1)}
    dense_ranks = {key: rank for rank, (key, _) in enumerate(dense, 1)}
    candidates = []
    for key in lexical_ranks.keys() | dense_ranks.keys():
        ranks = lexical_ranks.get(key), dense_ranks.get(key)
        score = sum(1 / (RRF_CONSTANT + rank) for rank in ranks if rank is not None)
        candidates.append(Candidate(key, score, *ranks))
    return sorted(candidates, key=lambda c: (-c.score, c.block_id))


class UnknownPaper(ValueError):
    """The selected paper version is absent from the open index."""


def retrieve(index: Index, paper_id: str, dimension: str, mode: str, top_k: int = MAX_HITS):
    """Return a single ordered list. Index zero is rank one, including on standalone modes."""
    if mode not in MODES or dimension not in QUERIES:
        raise ValueError("unknown mode or dimension")
    if type(top_k) is not int or not 1 <= top_k <= MAX_HITS:
        raise ValueError(f"top_k must be an integer between 1 and {MAX_HITS}")
    if not index.db.execute("SELECT 1 FROM papers WHERE paper_version_id = ?", (paper_id,)).fetchone():
        raise UnknownPaper(f"unknown paper version: {paper_id}")

    if mode == "lexical":
        hits = _lexical(index, paper_id, QUERIES[dimension], top_k)
        return [Candidate(key, score, lexical_rank=i) for i, (key, score) in enumerate(hits, 1)]
    if mode == "dense":
        hits = _dense(index, paper_id, dimension, top_k)
        return [Candidate(key, score, dense_rank=i) for i, (key, score) in enumerate(hits, 1)]

    lexical = _lexical(index, paper_id, QUERIES[dimension], RRF_DEPTH)
    dense = _dense(index, paper_id, dimension, RRF_DEPTH)
    return _fuse(lexical, dense)[:top_k]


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
    command = parser.add_subparsers(dest="command", required=True).add_parser("inspect")
    command.add_argument("--bundle", type=Path, required=True)
    command.add_argument("--paper-id", required=True)
    command.add_argument("--dimension", choices=QUERIES, required=True)
    command.add_argument("--mode", choices=MODES, required=True)
    command.add_argument("--top-k", type=int, choices=range(1, MAX_HITS + 1), default=MAX_HITS)
    args = parser.parse_args()
    try:
        with open_index(args.bundle) as index:
            trace = inspect(index, args.paper_id, args.dimension, args.mode, args.top_k)
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"Retrieval error: {error}\n")
    print(json.dumps(trace, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
