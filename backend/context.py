"""Select whole ranked passages within a serialized UTF-8 byte budget."""

import json
from time import perf_counter
from typing import Literal

from ingestion.contracts import Contract

from .retrieval import search


COUNT_RULE = "utf8-bytes-v1"


def serialize(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def units(text):
    return len(text.encode("utf-8"))


EMPTY_CONTEXT_BYTES = units(serialize({"blocks": []}))
DEFAULT_CONTEXT_BYTES = 3200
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
