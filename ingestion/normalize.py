"""Deterministic, page-local evidence blocks from pinned PDF text."""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pymupdf

from .contracts import MAX_BLOCK_UTF8_BYTES, ROOT, Paper, ParserConfig, SourceSpan, digest
from .ingest_papers import FULL_PAPERS, AcquisitionError, open_verified_pdf, pdf_cache_path, pdf_manifest, pdf_metadata


OPTIONS_VERSION = "page-blocks-v1"
NORMALIZATION_VERSION = "nfc-whitespace-v1"
ADAPTIVE_CORRECTIONS_VERSION = "adaptive-columns-v1"
ADAPTIVE_REVISION = "2403.14403v2"
ADAPTIVE_PDF_SHA256 = "12d262c682626c26a98bdafc7ec5dc6af3fae8247d26d4f2c712b1599dafce62"
ADAPTIVE_CORRECTED_PAGES = (8, 14)
SHORT_BLOCK_BYTES = 320
WORD = re.compile(r"\S+")


class NormalizationError(ValueError):
    """Source text or parser settings could not produce verifiable blocks."""


def pdf_records(dataset):
    manifest = pdf_manifest(dataset)
    validate_parser(manifest.parser)
    passages = []
    for paper in manifest.papers:
        rows = normalize_paper(ROOT, paper, manifest.parser, full_text=dataset == FULL_PAPERS)
        passages.extend(rows)
    return *pdf_metadata(dataset, manifest), passages


def normalize_text(text: str) -> str:
    """Use NFC, remove soft hyphens, and collapse whitespace."""
    return " ".join(unicodedata.normalize("NFC", text.replace("\u00ad", "")).split())


def validate_parser(parser: ParserConfig) -> None:
    if parser.version != pymupdf.__version__:
        raise NormalizationError(f"PyMuPDF {parser.version} is pinned, installed {pymupdf.__version__}")
    if parser.options_version != OPTIONS_VERSION or parser.sort:
        raise NormalizationError("unsupported PyMuPDF extraction options")
    if parser.normalization_version != NORMALIZATION_VERSION:
        raise NormalizationError("unsupported text normalization version")
    if parser.corrections_version not in {"none", ADAPTIVE_CORRECTIONS_VERSION}:
        raise NormalizationError("unsupported layout correction version")


@dataclass(frozen=True)
class NativeBlock:
    text: str
    span: SourceSpan


def native_blocks(page: pymupdf.Page, parser: ParserConfig) -> dict[int, NativeBlock]:
    blocks = {}
    for x0, y0, x1, y1, text, number, kind in page.get_text(parser.text_mode, sort=parser.sort):
        if kind != 0 or not normalize_text(text):
            continue
        bbox = (x0, y0, x1, y1)
        if number in blocks or not pymupdf.Rect(bbox).intersects(page.rect):
            raise NormalizationError(f"invalid native block {number} on physical page {page.number + 1}")
        blocks[number] = NativeBlock(text, SourceSpan(native_block=number, start=0, end=len(text), bbox=bbox))
    return blocks


def edit_span(span: SourceSpan, start: int, end: int) -> SourceSpan:
    return SourceSpan(native_block=span.native_block, start=start, end=end, bbox=span.bbox)


def adaptive_groups(page: int, blocks: dict[int, NativeBlock]) -> list[list[SourceSpan]]:
    """Rejoin passages that cross columns around the tables and figures."""
    groups = {number: [[block.span]] for number, block in blocks.items()}
    try:
        if page == 8:
            left, right = blocks[7], blocks[13]
            if not left.text.rstrip().endswith("utilizing inductive") or not right.text.startswith("bias in datasets"):
                raise ValueError("unexpected table-adjacent text")
            groups[7] = [[left.span, right.span]]
            del groups[13]
        else:
            left, right = blocks[17], blocks[28]
            before = left.text.index("4) Self-RAG.")
            after = right.text.index("5) Adaptive-RAG.")
            if (
                not left.text.rstrip().endswith("This baseline (Asai et al., 2024)")
                or not right.text.startswith("trains the LLM to")
            ):
                raise ValueError("unexpected figure-adjacent text")
            groups[17] = [
                [edit_span(left.span, 0, before)],
                [edit_span(left.span, before, left.span.end), edit_span(right.span, 0, after)],
            ]
            groups[28] = [[edit_span(right.span, after, right.span.end)]]
    except (KeyError, ValueError) as error:
        raise NormalizationError(f"Adaptive-RAG correction anchors failed on physical page {page}") from error
    return [group for groups_for_block in groups.values() for group in groups_for_block]


def span_text(span: SourceSpan, native: dict[int, NativeBlock]) -> str:
    return native[span.native_block].text[span.start:span.end]


def split_span(span: SourceSpan, native: dict[int, NativeBlock]) -> Iterator[SourceSpan]:
    """Split an oversized native span at word boundaries, retaining raw offsets."""
    start = span.start
    chars = native[span.native_block].text
    size = 0
    for match in WORD.finditer(chars, span.start, span.end):
        word_size = len(normalize_text(match[0]).encode("utf-8"))
        if not word_size:
            continue
        if word_size > MAX_BLOCK_UTF8_BYTES:
            raise NormalizationError("a single source word exceeds the block byte limit")
        if size and size + 1 + word_size > MAX_BLOCK_UTF8_BYTES:
            yield edit_span(span, start, match.start())
            start = match.start()
            size = 0
        size += word_size + (1 if size else 0)
    if size:
        yield edit_span(span, start, span.end)


def bounded_groups(
    spans: list[SourceSpan], native: dict[int, NativeBlock]
) -> Iterator[tuple[str, list[SourceSpan]]]:
    text = " ".join(normalize_text(span_text(span, native)) for span in spans)
    if len(text.encode("utf-8")) <= MAX_BLOCK_UTF8_BYTES:
        yield text, spans
        return
    for span in spans:
        for piece in split_span(span, native):
            yield normalize_text(span_text(piece, native)), [piece]


def full_page_groups(groups: list[list[SourceSpan]], native: dict[int, NativeBlock]) -> list[list[SourceSpan]]:
    """Keep short labels, equations and table cells with their page context."""
    result = []
    size = 0
    for i, group in enumerate(groups):
        text = " ".join(normalize_text(span_text(s, native)) for s in group)
        # Some PDF font fragments contain only controls or private-use glyphs.
        if not any(c.isprintable() and not c.isspace() for c in text):
            continue
        length = len(text.encode("utf-8"))
        # Keep partial column spans at the edges so the PDF reader can
        # still find the quote as one contiguous sequence of glyphs.
        previous = result[-1][-1] if result else None
        short_tail = i == len(groups) - 1 and length < SHORT_BLOCK_BYTES
        if (previous and (size < SHORT_BLOCK_BYTES or short_tail)
                and size + 1 + length <= MAX_BLOCK_UTF8_BYTES
                and group[0].start == 0 and previous.end == native[previous.native_block].span.end):
            result[-1].extend(group)
            size += 1 + length
        else:
            result.append(list(group))
            size = length
    return result


def normalize_paper(root: Path, paper: Paper, parser: ParserConfig, *, full_text=False) -> list[dict]:
    pin = paper.pdf.pin
    apply_adaptive_corrections = (
        paper.paper_version_id == ADAPTIVE_REVISION
        and parser.corrections_version == ADAPTIVE_CORRECTIONS_VERSION
    )
    if apply_adaptive_corrections and pin.sha256 != ADAPTIVE_PDF_SHA256:
        raise NormalizationError("Adaptive-RAG layout corrections require the original PDF checksum")
    identity = [
        paper.paper_version_id, pin.sha256, parser.model_dump(mode="json"),
        unicodedata.unidata_version, MAX_BLOCK_UTF8_BYTES,
    ]
    if full_text:
        identity.append(FULL_PAPERS)
    source_url = str(paper.pdf.versioned_url or paper.pdf.path)
    passages = []

    try:
        with open_verified_pdf(pdf_cache_path(root, paper), paper) as document:
            for number, page in enumerate(document, start=1):
                native = native_blocks(page, parser)
                if apply_adaptive_corrections and number in ADAPTIVE_CORRECTED_PAGES:
                    groups = adaptive_groups(number, native)
                else:
                    groups = [[block.span] for block in native.values()]

                if full_text:
                    groups = full_page_groups(groups, native)
                for group in groups:
                    for text, spans in bounded_groups(group, native):
                        passages.append({
                            "passage_id": digest([*identity, len(passages)]),
                            "document_id": paper.paper_version_id,
                            "text": text, "content_sha256": sha256(text.encode()).hexdigest(),
                            "locator": {"kind": "pdf_page", "value": number, "revision": paper.paper_version_id,
                                        "source_link": f"{source_url}#page={number}",
                                        "source_spans": [span.model_dump(mode="json") for span in spans]},
                        })
    except (AcquisitionError, OSError, RuntimeError, ValueError) as error:
        raise NormalizationError(f"{paper.paper_version_id}: {error}") from error

    if not passages:
        raise NormalizationError("PDF produced no canonical blocks")
    return passages
