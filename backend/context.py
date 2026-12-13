"""Pack ranked search results or assemble the legacy comparison evidence."""

import argparse
import json
import sqlite3
from itertools import zip_longest
from pathlib import Path
from time import perf_counter
from typing import Literal

from ingestion.contracts import Contract

from .embeddings import QUERIES
from .indexing import open_index
from .retrieval import MAX_HITS, MODES, inspect, search

# Local budgeting units are single UTF-8 bytes. Provider usage is reported separately.
COUNT_RULE = "utf8-bytes-v1"
PAPER_LIMIT = 3200
REQUEST_LIMIT = 16384
# A complete twelve-cell matrix repeats canonical citation IDs in its JSON.
OUTPUT_LIMIT = 3200
# Development run: dense supplied complete labeled evidence for 12 of 16 tasks.
DEFAULT_MODE = "dense"


def serialize(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def units(text):
    return len(text.encode("utf-8"))


EMPTY_CONTEXT_BYTES = units(serialize({"blocks": []}))
MAX_CONTEXT_BYTES = 32 * 1024


class SelectionDecision(Contract):
    rank: int
    passage_id: str
    decision: Literal["supplied", "over_budget", "duplicate"]
    bytes_before: int
    trial_bytes: int | None
    span: tuple[int, int] | None


class SearchContext(Contract):
    count_rule: Literal["utf8-bytes-v1"] = COUNT_RULE
    cap_bytes: int
    used_bytes: int
    serialized: str
    supplied_ids: list[str]
    decisions: list[SelectionDecision]


def check_budget(cap):
    if type(cap) is not int or not EMPTY_CONTEXT_BYTES <= cap <= MAX_CONTEXT_BYTES:
        raise ValueError(f"context budget must be {EMPTY_CONTEXT_BYTES} to {MAX_CONTEXT_BYTES} bytes")


def search_with_context(index, query, *, context_bytes, **options):
    check_budget(context_bytes)
    start = perf_counter()
    ranked = search(index, query, **options)
    retrieved = perf_counter()
    context = pack_ranked(ranked["results"], context_bytes)
    return {**ranked, "context": context, "retrieval_ms": (retrieved - start) * 1000,
            "packing_ms": (perf_counter() - retrieved) * 1000}


def pack_ranked(hits, cap: int) -> SearchContext:
    """Consider each unique passage once in rank order, skipping oversized hits."""
    check_budget(cap)
    blocks = []
    seen = set()
    decisions = []
    used = EMPTY_CONTEXT_BYTES
    for hit in hits:
        key = hit["passage_id"]
        before = used
        trial = None
        span = None
        if key in seen:
            decision = "duplicate"
        else:
            seen.add(key)
            text = hit["text"]
            block = {"id": key, "span": [0, len(text)], "text": text}
            # The compact JSON list adds one comma after the first accepted block.
            trial = used + units(serialize(block)) + int(bool(blocks))
            if trial <= cap:
                decision = "supplied"
                blocks.append(block)
                span = (0, len(text))
                used = trial
            else:
                decision = "over_budget"
        decisions.append(SelectionDecision(rank=hit["rank"], passage_id=key, decision=decision,
                                           bytes_before=before, trial_bytes=trial, span=span))
    return SearchContext(cap_bytes=cap, used_bytes=used, serialized=serialize({"blocks": blocks}),
                         supplied_ids=[block["id"] for block in blocks], decisions=decisions)


def check_request(serialized_input, output_tokens):
    """Apply the application limit to the complete text, reserving the output allocation."""
    if type(output_tokens) is not int or not 1 <= output_tokens <= OUTPUT_LIMIT:
        raise ValueError("invalid output token allocation")
    size = units(serialized_input)
    if size + output_tokens > REQUEST_LIMIT:
        raise ValueError("serialized request exceeds the combined input/output budget")
    return size


def pack_paper(index, paper_id, mode, cap=PAPER_LIMIT):
    if type(cap) is not int or cap < 1:
        raise ValueError("invalid per-paper budget")
    section = {"paper_version_id": paper_id, "blocks": []}
    if units(serialize(section)) > cap:
        raise ValueError("per-paper budget cannot fit the empty paper envelope")

    ranked = {}
    evidence = {}
    for dimension in QUERIES:
        hits = inspect(index, paper_id, dimension, mode, MAX_HITS)["candidates"]
        ranked[dimension] = []
        for hit in hits:
            block = hit["evidence"]
            evidence[hit["block_id"]] = block
            ranked[dimension].append({k: v for k, v in hit.items() if k != "evidence"})

    decisions = {}
    for level in zip_longest(*ranked.values()):
        for hit in level:
            if hit is None:
                continue
            key = hit["block_id"]
            if key in decisions:
                hit["decision"] = "duplicate" if decisions[key] == "supplied" else "over_budget"
                continue
            text = evidence[key]["text"]
            # Offsets count Unicode code points in canonical text, end exclusive.
            section["blocks"].append({"id": key, "span": [0, len(text)], "text": text})
            if units(serialize(section)) > cap:
                section["blocks"].pop()
                decisions[key] = "over_budget"
            else:
                decisions[key] = "supplied"
            hit["decision"] = decisions[key]

    trace = {"paper_version_id": paper_id, "rankings": ranked, "input_units": units(serialize(section)),
             "supplied": [{"id": b["id"], "span": b["span"]} for b in section["blocks"]]}
    return section, trace


def assemble(index, paper_ids, mode=DEFAULT_MODE, *, cap=PAPER_LIMIT, output_tokens=OUTPUT_LIMIT):
    if len(paper_ids) not in (2, 3) or len(set(paper_ids)) != len(paper_ids):
        raise ValueError("select two or three distinct paper versions")
    sections, traces = [], []
    for paper_id in paper_ids:
        section, trace = pack_paper(index, paper_id, mode, cap)
        sections.append(section)
        traces.append(trace)
    context = serialize({"version": 1, "papers": sections})
    return {"context": context, "count_rule": COUNT_RULE, "per_paper_limit": cap,
            "input_units": check_request(context, output_tokens), "max_output_tokens": output_tokens,
            "mode": mode, "papers": traces}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--paper-id", action="append", required=True)
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)
    args = parser.parse_args()
    try:
        with open_index(args.bundle) as index:
            result = assemble(index, args.paper_id, args.mode)
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"Context error: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
