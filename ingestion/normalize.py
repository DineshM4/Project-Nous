"""Deterministic, page-local evidence blocks from pinned PDF text."""

import json
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pymupdf

from .contracts import CanonicalBlock, PageLocator, Paper, ParserConfig, PdfPin, SourceSpan
from .ingest_papers import AcquisitionError, open_verified_pdf, pdf_cache_path


MAX_BLOCK_UTF8_BYTES = 2048
OPTIONS_VERSION = "page-blocks-v1"
NORMALIZATION_VERSION = "nfc-whitespace-v1"
ADAPTIVE_CORRECTIONS_VERSION = "adaptive-columns-v1"
ADAPTIVE_REVISION = "2403.14403v2"
ADAPTIVE_PDF_SHA256 = "12d262c682626c26a98bdafc7ec5dc6af3fae8247d26d4f2c712b1599dafce62"
ADAPTIVE_CORRECTED_PAGES = (8, 14)
WORD = re.compile(r"\S+")


class NormalizationError(Exception):
    """Source text or parser settings could not produce verifiable blocks."""


@dataclass(frozen=True)
class NormalizedPaper:
    pin: PdfPin
    blocks: list[CanonicalBlock]
    empty_pages: list[int]
    corrected_pages: list[int]


def stable_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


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


def normalize_paper(root: Path, paper: Paper, parser: ParserConfig) -> NormalizedPaper:
    pin = paper.pdf.pin
    if pin is None:
        raise NormalizationError("missing PDF pin")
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
    source_url = str(paper.pdf.versioned_url or paper.pdf.path)
    result = NormalizedPaper(pin=pin, blocks=[], empty_pages=[], corrected_pages=[])

    try:
        with open_verified_pdf(pdf_cache_path(root, paper), paper, pin) as (document, _):
            for number, page in enumerate(document, start=1):
                native = native_blocks(page, parser)
                if not native:
                    result.empty_pages.append(number)
                if apply_adaptive_corrections and number in ADAPTIVE_CORRECTED_PAGES:
                    groups = adaptive_groups(number, native)
                    result.corrected_pages.append(number)
                else:
                    groups = [[block.span] for block in native.values()]

                locator = PageLocator(kind="pdf_page", value=number)
                for group in groups:
                    for text, spans in bounded_groups(group, native):
                        ordinal = len(result.blocks)
                        result.blocks.append(CanonicalBlock(
                            block_id=sha256(stable_json([*identity, ordinal])).hexdigest(),
                            paper_version_id=paper.paper_version_id,
                            text=text,
                            content_sha256=sha256(text.encode("utf-8")).hexdigest(),
                            ordinal=ordinal,
                            locator=locator,
                            parser_version=parser.version,
                            source_link=f"{source_url}#page={number}",
                            source_spans=spans,
                        ))
    except (AcquisitionError, OSError, RuntimeError, ValueError) as error:
        raise NormalizationError(str(error)) from error

    if not result.blocks:
        raise NormalizationError("PDF produced no canonical blocks")
    return result
