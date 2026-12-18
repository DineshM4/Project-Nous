"""Score labeled source coordinates independently of passage boundaries and token counts."""

from collections import Counter, defaultdict
from hashlib import sha256
from typing import Literal

from pydantic import ConfigDict, Field, NonNegativeInt, PositiveInt

from backend.chunking import Slice
from ingestion.contracts import Contract, Digest, Text


class Range(Contract):
    model_config = ConfigDict(strict=True)
    # Alternatives in another pinned paper must name it explicitly.
    paper: Text | None = None
    element_id: Digest
    start: NonNegativeInt
    end: PositiveInt
    physical_page: PositiveInt
    anchor: Text
    anchor_sha256: Digest
    range_sha256: Digest


class Group(Contract):
    rationale: Text
    alternatives: list[list[Range]] = Field(min_length=1)


class Question(Contract):
    model_config = ConfigDict(strict=True)
    id: Text
    split: Literal["development", "reserved"]
    question: Text
    answerable: bool
    relevant_document_ids: list[Digest]
    paper: Text
    sha256: Digest
    extraction_id: Digest
    required_groups: list[Group]
    optional_ranges: list[Range]


def check_split(questions, protocol, split):
    """Check each reviewed split against its declared paper assignments, including controls."""
    expected = Counter({p["paper"]: protocol["questions_per_paper"] for p in protocol["papers"]
                        if p["split"] == split})
    if (not expected or any(q.split != split for q in questions)
            or Counter(q.paper for q in questions) != expected
            or sum(q.answerable for q in questions) != protocol["answerable_per_split"]
            or sum(not q.answerable for q in questions) != protocol["insufficient_per_split"]):
        raise ValueError("incorrect paper assignments or split counts")


def validate(questions, papers):
    """Bind labels to pinned extractions before retrieval. Never relocate gold by rank."""
    ids, texts, splits, losses = set(), set(), {}, {}
    lookup = {name: {e.element_id: e for e in doc.elements} for name, doc in papers.items()}
    owners = {key: name for name, elements in lookup.items() for key in elements}
    for q in questions:
        text = " ".join(q.question.casefold().split())
        if q.paper not in papers:
            raise ValueError("unknown paper")
        paper = papers[q.paper]
        if q.id in ids or text in texts:
            raise ValueError("duplicate question ID or question text")
        ids.add(q.id)
        texts.add(text)
        if splits.setdefault(paper.sha256, q.split) != q.split:
            raise ValueError("a paper appears in both splits")
        if q.sha256 != paper.sha256 or q.extraction_id != paper.extraction_id:
            raise ValueError("revision or extraction changed, revalidate labels")
        if q.answerable != bool(q.required_groups) or q.answerable != bool(q.relevant_document_ids):
            raise ValueError("inconsistent answerability")
        if not q.answerable and q.optional_ranges:
            raise ValueError("controls cannot carry explanatory evidence")
        required = {s.paper or q.paper for g in q.required_groups for a in g.alternatives for s in a}
        if (not required <= papers.keys() or (required and q.paper not in required)
                or sorted(q.relevant_document_ids) != sorted(papers[n].document_id for n in required)):
            raise ValueError("judged documents differ from required evidence")
        losses[q.id] = []
        for group in q.required_groups:
            if not all(group.alternatives):
                raise ValueError("empty alternative")
        for alternative in [q.optional_ranges, *(a for g in q.required_groups for a in g.alternatives)]:
            for span in alternative:
                if span.end <= span.start or sha256(span.anchor.encode()).hexdigest() != span.anchor_sha256:
                    raise ValueError("invalid interval or anchor hash")
                name = span.paper or q.paper
                if name not in lookup or owners.get(span.element_id, name) != name:
                    raise ValueError("span belongs to another paper")
                element = lookup[name].get(span.element_id)
                if element is None or not element.eligible:
                    losses[q.id].append(span.range_sha256)
                    continue
                quote = element.text[span.start:span.end]
                if (len(quote) != span.end - span.start or span.anchor not in quote
                        or span.physical_page not in {loc.page for loc in element.locations}
                        or sha256(quote.encode()).hexdigest() != span.range_sha256):
                    raise ValueError("annotation differs from pinned text or physical page")
    return losses


def union(spans):
    """Half-open intervals keyed by revision-specific element IDs. Joining newlines have no length."""
    merged = defaultdict(list)
    for s in sorted(spans, key=lambda x: (x.element_id, x.start, x.end)):
        if not 0 <= s.start < s.end:
            raise ValueError("invalid source range")
        ranges = merged[s.element_id]
        if ranges and s.start <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], s.end))
        else:
            ranges.append((s.start, s.end))
    return [Slice(key, a, b) for key, ranges in merged.items() for a, b in ranges]


def length(spans):
    return sum(s.end - s.start for s in spans)


def coverage(groups, blocks):
    """Each block contains source spans and the hash of its rendered text."""
    spans = [s for block, _ in blocks for s in block]
    unique = union(spans)
    by_element = defaultdict(list)
    for s in unique:
        by_element[s.element_id].append(s)

    def covered(gold):
        return sum(max(0, min(s.end, t.end) - max(s.start, t.start))
                   for s in gold for t in by_element[s.element_id])

    best, matched = [], []
    for group in groups:
        alternatives = [union(alt) for alt in group.alternatives]
        chosen = max(alternatives, key=lambda a: covered(a) / length(a))
        matched.append(covered(chosen) == length(chosen))
        best.extend(chosen)
    gold = union(best)
    copies = defaultdict(set)
    for block, text_hash in blocks:
        copies[text_hash].add(tuple((s.element_id, s.start, s.end) for s in block))
    return dict(groups=matched, group_recall=sum(matched) / len(matched) if matched else None,
                complete=all(matched) if matched else None,
                character_coverage=covered(gold) / length(gold) if gold else None,
                unique_chars=length(unique), repeated_fraction=1 - length(unique) / length(spans) if spans else None,
                distinct_location_copies=sum(len(locations) - 1 for locations in copies.values()))
