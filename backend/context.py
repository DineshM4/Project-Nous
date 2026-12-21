"""Pack verified source intervals under a single offline MiniLM token budget."""

import json
from functools import cache
from time import perf_counter
from typing import Literal

from pydantic import Field

from ingestion.contracts import Contract, Digest, PaperLocation, PrivateLocation, RecordLocation

from . import dense, token_windows
from .evidence import Block, Slice, Sources, difference
from .retrieval import search


Expansion = Literal["flat", "neighbors", "parent"]
DEFAULT_CONTEXT_TOKENS = 1024
MIN_CONTEXT_TOKENS = 10  # {"blocks":[]} including [CLS] and [SEP]
MAX_CONTEXT_TOKENS = 32768


@cache
def counter():
    # Reuse only the tokenizer and its untruncated count method, never the embedding window limit.
    budget = token_windows.TokenBudget.for_model("minilm")
    if budget.count(serialize([])) != MIN_CONTEXT_TOKENS:
        raise ValueError("MiniLM envelope count mismatch")
    return budget


class Attempt(Contract):
    proposal: Literal["core", "parent", "neighbors", "previous", "next"]
    reason: Literal["supplied", "duplicate", "overlap", "expanded", "reduced", "over_budget",
                    "missing_parent", "missing_neighbor", "counter_unavailable"]
    tokens_before: int | None
    trial_tokens: int | None = None
    added: list[Slice] = Field(default_factory=list)


class Decision(Contract):
    rank: int
    passage_id: str
    spans: tuple[Slice, ...]
    decision: Literal["supplied", "duplicate", "overlap", "over_budget", "counter_unavailable"]
    duplicate_of: str | None = None
    evidence_id: Digest | None = None
    attempts: list[Attempt]


class Evidence(Contract):
    id: Digest
    document_id: str
    revision: str
    extraction_id: Digest
    text: str
    spans: tuple[Slice, ...]
    locator: PrivateLocation | PaperLocation | RecordLocation
    match_ids: list[str]
    context_only: list[Slice]
    section_paths: list[list[str]]


class SearchContext(Contract):
    status: Literal["packed", "counter_unavailable"]
    count_rule: Literal["minilm-json-specials-v1"] = "minilm-json-specials-v1"
    counter_revision: str = dense.MINILM["tokenizer_revision"]
    counter_sha256: str = token_windows.TOKENIZER_SHA256
    cap_tokens: int
    used_tokens: int | None
    serialized: str | None
    supplied_ids: list[str]
    evidence: list[Evidence]
    decisions: list[Decision]


def serialize(blocks):
    return json.dumps({"blocks": blocks}, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def check_budget(cap):
    if type(cap) is not int or not MIN_CONTEXT_TOKENS <= cap <= MAX_CONTEXT_TOKENS:
        raise ValueError(f"context budget must be {MIN_CONTEXT_TOKENS} to {MAX_CONTEXT_TOKENS} tokens")


def search_with_context(index, query, *, context_tokens=DEFAULT_CONTEXT_TOKENS, expansion="flat", **options):
    check_budget(context_tokens)
    if expansion not in ("flat", "neighbors", "parent"):
        raise ValueError("unknown expansion mode")
    start = perf_counter()
    ranked = search(index, query, **options)
    retrieved = perf_counter()
    hits = ranked["results"]
    order = ranked["mmr"] or [h["passage_id"] for h in hits]
    sources = Sources(index, order, expansion)
    context = pack_ranked(sources, hits, context_tokens, expansion, ranked["mmr"])
    return {**ranked, "context": context, "expansion": expansion, "context_tokens": context_tokens,
            "retrieval_ms": (retrieved - start) * 1000, "packing_ms": (perf_counter() - retrieved) * 1000}


def pack_ranked(sources, hits, cap, expansion="flat", order=None):
    """Try every core first, then bounded expansions. Only a fitting trial replaces selected."""
    check_budget(cap)
    priority = {key: i for i, key in enumerate(order or [])}
    try:
        tokenizer = counter()
    except (OSError, ValueError, ImportError):
        decisions = [Decision(rank=h["rank"], passage_id=h["passage_id"], decision="counter_unavailable",
                              spans=sources.children[h["passage_id"]].spans,
                              attempts=[Attempt(proposal="core", reason="counter_unavailable", tokens_before=None)])
                     for h in hits]
        return SearchContext(status="counter_unavailable", cap_tokens=cap, used_tokens=None, serialized=None,
                             supplied_ids=[], evidence=[], decisions=decisions)

    selected = []
    envelope = serialize([])
    used = tokenizer.count(envelope)
    decisions, accepted = {}, []
    alternates = []
    # MMR can change packing order, but the highest-ranked copy owns repeated text.
    best = {h["text"]: h["passage_id"] for h in reversed(hits)}
    projected = cache(sources.project)

    def attempt(name, spans, key, reason):
        nonlocal selected, used, envelope
        if spans is None:
            missing = "missing_parent" if name == "parent" else "missing_neighbor"
            return Attempt(proposal=name, reason=missing, tokens_before=used)
        core = name == "core"
        if not core and any(not any(difference(duplicate, spans)) for duplicate in alternates):
            return Attempt(proposal=name, reason="duplicate", tokens_before=used)
        trial = sources.include(selected, Block(spans, (key,) if core else ()))
        added = list(difference(spans, [s for block in selected for s in block.spans]))
        before = used
        rendered = serialize([projected(block.spans) for block in trial])
        cost = tokenizer.count(rendered)
        if cost > cap:
            reason = "over_budget"
            added = []
        else:
            if not added:
                reason = "overlap"
            selected, used, envelope = trial, cost, rendered
        return Attempt(proposal=name, reason=reason, tokens_before=before, trial_tokens=cost, added=added)

    trace = []
    for hit in sorted(hits, key=lambda h: priority.get(h["passage_id"], 0)):
        key = hit["passage_id"]
        spans = sources.children[key].spans
        if projected(spans)["text"] != hit["text"]:
            raise ValueError("ranked text differs from verified source")
        original = best[hit["text"]]
        alternate = original if original != key or key in decisions else None
        if alternate is not None:
            step = Attempt(proposal="core", reason="duplicate", tokens_before=used)
            if sources.children[alternate].spans != spans:
                alternates.append(spans)
        else:
            step = attempt("core", spans, key, "supplied")
            if step.reason != "over_budget":
                accepted.append(key)
        decision = Decision(rank=hit["rank"], passage_id=key, spans=spans, decision=step.reason,
                            duplicate_of=alternate, attempts=[step])
        decisions.setdefault(key, decision)
        trace.append(decision)

    if expansion != "flat":
        for key in accepted:
            for name, spans in sources.proposals(key, expansion):
                reduced = name != expansion
                step = attempt(name, spans, key, "reduced" if reduced else "expanded")
                decisions[key].attempts.append(step)
                if step.reason in ("expanded", "reduced") or (name == "neighbors" and step.reason == "overlap"):
                    break

    evidence = []
    for block in selected:
        item = projected(block.spans)
        doc = sources.document(block.spans)
        revision, extraction = sources.identities[doc]
        matches = sorted(block.matches, key=accepted.index)
        cores = []
        for key in matches:
            decisions[key].evidence_id = item["id"]
            cores.extend(decisions[key].spans)
        evidence.append(Evidence(**item, document_id=doc, revision=revision, extraction_id=extraction,
                                 spans=block.spans, locator=sources.locator(block.spans), match_ids=matches,
                                 section_paths=sources.section_paths(block.spans),
                                 context_only=list(difference(block.spans, cores))))
    trace.sort(key=lambda d: d.rank)
    return SearchContext(status="packed", cap_tokens=cap, used_tokens=used, serialized=envelope,
                         supplied_ids=accepted, evidence=evidence, decisions=trace)
