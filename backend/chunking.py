"""Build source-linked children and bounded context from one inspected document."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import pairwise
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field, model_validator

from ingestion.contracts import Contract, Element, Inspection, digest
from . import dense
from .token_windows import CHILD_LIMIT, TokenBudget

Profile = Literal["minilm", "bge-m3"]
PARENT_LIMIT = {"minilm": 768, "bge-m3": 1536}
OVERLAP = {"minilm": 32, "bge-m3": 64}
THRESHOLD = {"minilm": 0.65, "bge-m3": 0.55}


class ChunkConfig(Contract):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, frozen=True)
    preset: Literal["fixed", "sliding", "structure", "semantic"] = "structure"
    profile: Profile = "minilm"
    limit: int = Field(default_factory=lambda d: CHILD_LIMIT[d["profile"]], gt=0)
    parent_limit: int = Field(default_factory=lambda d: PARENT_LIMIT[d["profile"]], gt=0, le=8192)
    boundary_model: Profile | None = None
    overlap: int | None = Field(default=None, ge=0)
    minimum: int | None = Field(default=None, ge=0)
    threshold: float | None = Field(default=None, ge=-1, le=1)
    hierarchy: bool = True

    @model_validator(mode="after")
    def validate_limits(self):
        if self.limit > dense.PROFILES[self.profile]["max_wordpieces"]:
            raise ValueError("chunk limit exceeds the tokenizer profile")
        if self.hierarchy and self.limit > self.parent_limit:
            raise ValueError("parent limit must accommodate one child")
        if self.boundary_model and self.preset != "semantic":
            raise ValueError("boundary model applies only to semantic chunks")
        return self

    def budget(self):
        return TokenBudget.for_model(self.profile, self.limit)

    def boundaries(self, budget):
        if budget.profile != self.profile or budget.limit != self.limit:
            raise ValueError("inconsistent tokenizer or limit")
        settings = {"version": 2, "profile": self.profile, "parent_limit": self.parent_limit,
                    "overhead": budget.limit - budget.capacity, "renderer": "newline-v1", "preset": self.preset,
                    "limit": self.limit, "tokenizer": budget.identity}
        if self.preset == "sliding":
            overlap = OVERLAP[self.profile] if self.overlap is None else self.overlap
            if overlap >= budget.capacity:
                raise ValueError("sliding overlap must be below usable capacity")
            settings["overlap"] = overlap
        elif self.overlap is not None:
            raise ValueError("overlap applies only to sliding windows")
        if self.preset in ("semantic", "structure"):
            settings["segmenter"] = "pysbd-0.3.4-en"
        if self.preset == "semantic":
            minimum = 64 if self.minimum is None else self.minimum
            if minimum > budget.capacity:
                raise ValueError("semantic minimum exceeds usable capacity")
            model = self.boundary_model or self.profile
            settings.update(minimum=minimum, threshold=THRESHOLD[model] if self.threshold is None else self.threshold,
                            boundary_model=dense.PROFILES[model])
        elif self.minimum is not None or self.threshold is not None:
            raise ValueError("minimum and threshold apply only to semantic chunks")
        return settings


@dataclass(frozen=True)
class Slice:
    element_id: str
    start: int
    end: int


def render(elements: dict[str, Element], spans: tuple[Slice, ...]) -> str:
    """One contiguous slice per element. The joining newline has no source coordinates."""
    parts = []
    previous = None
    previous_end = 0
    for span in spans:
        element = elements[span.element_id]
        if not element.eligible or not 0 <= span.start < span.end <= len(element.text):
            raise ValueError("ineligible or out-of-range source slice")
        if previous is not None and (element.ordinal != previous.ordinal + 1 or span.start
                                     or previous_end != len(previous.text)):
            raise ValueError("discontinuous source slices")
        parts.append(element.text[span.start:span.end])
        previous, previous_end = element, span.end
    return "\n".join(parts)


@dataclass
class Child:
    passage_id: str
    document_id: str
    ordinal: int
    run_start: int
    section_id: str | None
    spans: tuple[Slice, ...]
    text: str
    text_sha256: str
    token_count: int
    parent_id: str | None = None


@dataclass(frozen=True)
class Parent:
    parent_id: str
    document_id: str
    section_id: str | None
    kind: str
    first_ordinal: int
    last_ordinal: int
    spans: tuple[Slice, ...]
    token_count: int


@dataclass
class ChunkSet:
    document_id: str
    extraction_id: str
    boundaries: dict
    children: list[Child] = field(default_factory=list)
    parents: list[Parent] = field(default_factory=list)
    forced_splits: list[str] = field(default_factory=list)
    short_ordinals: list[int] = field(default_factory=list)
    unit_count: int = 0
    inference_seconds: float = field(default=0, compare=False)

    def neighbors(self, ordinal: int, *, allowed: set[str] | None = None):
        """Return previous and next in O(1). Never jump over a denied or absent child."""
        if not 0 <= ordinal < len(self.children):
            raise ValueError("unknown child ordinal")
        anchor = self.children[ordinal]

        def get(index):
            if not 0 <= index < len(self.children):
                return None
            other = self.children[index]
            if (anchor.section_id is None or anchor.section_id != other.section_id
                    or anchor.run_start != other.run_start or anchor.document_id != other.document_id):
                return None
            if allowed is not None and (anchor.passage_id not in allowed or other.passage_id not in allowed):
                return None
            return other

        return get(ordinal - 1), get(ordinal + 1)


class _Stream:
    """Index one continuous run once. Map character intervals in O(log n + touched elements)."""

    def __init__(self, elements: list[Element]):
        self.elements = elements
        self.text = "\n".join(e.text for e in elements)
        self.starts = []
        self.ends = []
        start = 0
        for e in elements:
            self.starts.append(start)
            self.ends.append(start + len(e.text))
            start = self.ends[-1] + 1

    def slices(self, start, end):
        first = bisect_right(self.ends, start)
        stop = bisect_left(self.starts, end)
        return tuple(Slice(self.elements[i].element_id, max(0, start - self.starts[i]),
                           min(self.ends[i], end) - self.starts[i]) for i in range(first, stop))


def _streams(elements, split_sections):
    run = []
    for ordinal, element in enumerate(elements):
        if element.ordinal != ordinal:
            raise ValueError("unexpected source ordinal")
        if run and (not element.eligible or element.page_range != run[-1].page_range
                    or split_sections and element.section_id != run[-1].section_id):
            yield _Stream(run)
            run = []
        if element.eligible:
            if not element.text.strip():
                raise ValueError("empty eligible element")
            run.append(element)
    if run:
        yield _Stream(run)


def _parts(element, segmenter):
    """Use sentence or row boundaries only when they preserve every source character."""
    text = element.text
    if element.kind in ("table", "code"):
        cuts = [i + 1 for i, char in enumerate(text) if char == "\n" and i + 1 < len(text)]
    else:
        spans = segmenter.segment(text)
        if any(s.sent != text[s.start:s.end] for s in spans) or any(a.end > b.start for a, b in pairwise(spans)):
            raise ValueError("invalid sentence offsets")
        cuts = [s.start for s in spans[1:]]
    start = 0
    last = len(text.rstrip())
    for end in cuts:
        if end < last and text[start:end].strip():
            yield start, end
            start = end
    yield start, len(text)


def _units(stream, budget, segmenter, semantic, result):
    """Prefer contiguous caption pairs, then whole paragraphs, sentences/rows and fixed splits."""
    i = 0
    while i < len(stream.elements):
        element = stream.elements[i]
        start, end = stream.starts[i], stream.ends[i]
        i += 1
        if i < len(stream.elements):
            following = stream.elements[i]
            if (following.element_id in element.caption_ids or element.element_id in following.caption_ids):
                pair_end = stream.ends[i]
                if budget.count(stream.text[start:pair_end]) <= budget.limit:
                    yield start, pair_end
                    i += 1
                    continue
        if not semantic and budget.count(element.text) <= budget.limit:
            yield start, end
            continue
        for left, right in _parts(element, segmenter):
            part = element.text[left:right]
            if budget.count(part) <= budget.limit:
                yield start + left, start + right
            else:
                result.forced_splits.append(element.element_id)
                for a, b in budget.windows(part):
                    yield start + left + a, start + left + b


def _group(text, units, budget, settings, vectors):
    """Greedy exact fits, plus adjacent cosine in O(units × width). Hard limits win."""
    start, end = units[0]
    groups = []
    for i, (left, right) in enumerate(units[1:], 1):
        split = budget.count(text[start:right]) > budget.limit
        if not split and vectors is not None and budget.content_count(text[start:end]) >= settings["minimum"]:
            split = vectors[i - 1] @ vectors[i] < settings["threshold"]
        if split:
            groups.append((start, end))
            start = left
        end = right
    if (groups and vectors is not None and budget.content_count(text[start:end]) < settings["minimum"]
            and budget.count(text[groups[-1][0]:end]) <= budget.limit):
        start, _ = groups.pop()
    groups.append((start, end))
    return groups


def _embed(texts, result, spec, cache):
    result.unit_count = len(texts)
    if cache is not None:
        key = digest([spec, texts])
        if key in cache:
            return cache[key]
    start = perf_counter()
    matrix, truncated = dense.encode(texts, query=False, contract=spec)
    result.inference_seconds = perf_counter() - start
    if truncated:
        raise ValueError("semantic unit was truncated")
    dense.check_vectors(matrix, len(texts), spec["width"])
    if cache is not None:
        cache[key] = matrix
    return matrix


def _parents(result, stream, windows, children, budget, reliable):
    """Bound each parent to four children and a separate content cap, counting overlap once."""
    first = 0
    while first < len(children):
        section = children[first].section_id
        start = windows[first][0]
        last = first
        while section and last + 1 < min(first + 4, len(children)):
            if children[last + 1].section_id != section:
                break
            if budget.content_count(stream.text[start:windows[last + 1][1]]) > result.boundaries["parent_limit"]:
                break
            last += 1
        end = windows[last][1]
        family = children[first:last + 1]
        pid = digest(["parent-v1", result.document_id, [c.passage_id for c in family]])
        for child in family:
            child.parent_id = pid
        result.parents.append(Parent(pid, result.document_id, section, "section" if section in reliable else "group",
                                     family[0].ordinal, family[-1].ordinal, stream.slices(start, end),
                                     budget.content_count(stream.text[start:end])))
        first = last + 1


def chunk_document(document: Inspection, config: ChunkConfig, *, budget: TokenBudget | None = None,
                   unit_cache: dict[str, np.ndarray] | None = None) -> ChunkSet:
    """One inspected revision in, ordered children and optional parent extents out."""
    budget = budget or config.budget()
    settings = config.boundaries(budget)
    result = ChunkSet(document.document_id, document.extraction_id, settings)
    elements = {e.element_id: e for e in document.elements}
    if len(elements) != len(document.elements):
        raise ValueError("duplicate element ID")
    reliable = {s.section_id for s in document.sections if s.heading_id and s.level
                and "uncertain_heading_level" not in elements[s.heading_id].warnings}
    grouped = config.preset in ("structure", "semantic")
    semantic = config.preset == "semantic"
    streams = list(_streams(document.elements, grouped))
    units = []
    vectors = None
    if grouped:
        import pysbd

        segmenter = pysbd.Segmenter(language="en", clean=False, char_span=True)
        units = [list(_units(run, budget, segmenter, semantic, result)) for run in streams]
        if semantic and streams:
            spec = settings["boundary_model"]
            if spec["key"] != config.profile:
                # Bound individual inference units without changing the final grouping budget.
                other = TokenBudget.for_model(spec["key"], spec["max_wordpieces"])
                for run, ranges in zip(streams, units, strict=True):
                    split = []
                    for start, end in ranges:
                        text = run.text[start:end]
                        if other.count(text) <= other.limit:
                            split.append((start, end))
                            continue
                        for a, b in other.windows(text):
                            split.extend((start+a+i, start+a+j) for i, j in budget.windows(text[a:b]))
                    ranges[:] = split
            texts = [run.text[a:b] for run, ranges in zip(streams, units, strict=True) for a, b in ranges]
            vectors = _embed(texts, result, spec, unit_cache)

    offset = 0
    boundary_id = digest(settings)
    for i, stream in enumerate(streams):
        if grouped:
            stop = offset + len(units[i])
            windows = _group(stream.text, units[i], budget, settings, None if vectors is None else vectors[offset:stop])
            offset = stop
        else:
            windows = list(budget.windows(stream.text, settings.get("overlap", 0)))
        children = []
        for start, end in windows:
            spans = stream.slices(start, end)
            text = render(elements, spans)
            count = budget.count(text)
            content_count = budget.content_count(text)
            if not content_count or count > config.limit:
                raise ValueError("empty or oversized rendered chunk")
            sections = {elements[s.element_id].section_id for s in spans}
            section = sections.pop() if len(sections) == 1 else None
            pid = digest([document.document_id, boundary_id, [(s.element_id, s.start, s.end) for s in spans]])
            ordinal = len(result.children)
            child = Child(pid, document.document_id, ordinal, stream.elements[0].ordinal, section,
                          spans, text, sha256(text.encode()).hexdigest(), count)
            if semantic and content_count < settings["minimum"]:
                result.short_ordinals.append(ordinal)
            children.append(child)
            result.children.append(child)
        if config.hierarchy:
            _parents(result, stream, windows, children, budget, reliable)
    return result
