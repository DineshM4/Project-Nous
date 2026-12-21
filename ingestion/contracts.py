"""Pinned input contracts and source locations shared by builders and readers."""

import json
import re
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    HttpUrl,
    StringConstraints,
    field_validator,
    model_validator,
)


ROOT = Path(__file__).resolve().parents[1]
MAX_BLOCK_UTF8_BYTES = 2048
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
NonnegativeInt = Annotated[int, Field(strict=True, ge=0)]
EncoderKey = Literal["minilm", "bge-base"]
CollectionModel = Literal[EncoderKey, "lexical"]
Preset = Literal["fixed", "sliding", "structure", "semantic"]
RETIRED_ENCODERS = ("bge-m3", "qwen3")
MIGRATION_REQUIRED = (
    "Retired encoder. Keep the original index. Create a new collection with MiniLM or BGE-base, "
    "import the original PDFs and build a fresh index."
)
ReusePermission = Literal["pending", "allowed", "excluded"]
ARXIV_REVISION = re.compile(r"\d{4}\.\d{4,5}v[1-9]\d*")


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def stable_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value: object) -> str:
    return sha256(stable_json(value)).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ParserConfig(Contract):
    name: Literal["pymupdf"]
    version: Text
    options_version: Text
    text_mode: Literal["blocks"]
    sort: bool
    normalization_version: Text
    corrections_version: Text


class PdfPin(Contract):
    """Facts recorded together after acquiring the original bytes."""

    sha256: Digest
    acquired_at: AwareDatetime
    size_bytes: PositiveInt
    page_count: PositiveInt


class PdfSource(Contract):
    path: Text
    versioned_url: HttpUrl | None
    pin: PdfPin

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != value:
            raise ValueError("PDF path must be normalized and relative to the repository")
        if "\\" in value or path.suffix != ".pdf":
            raise ValueError("PDF path must end in .pdf and use POSIX separators")
        return value


class Attribution(Contract):
    title: Text
    authors: Annotated[list[Text], Field(min_length=1)]
    change_notice: Text
    copyright_notice: Text | None = Field(default=None, exclude_if=lambda value: value is None)


class SourceLicense(Contract):
    identifier: Text
    terms_url: HttpUrl | None = None
    evidence_url: HttpUrl | None = None
    deposit_terms_url: HttpUrl | None = None


class ApprovedBlock(Contract):
    block_id: Digest
    content_sha256: Digest


class PublicReuse(Contract):
    bundle_text: ReusePermission
    displayed_excerpts: ReusePermission
    note: Text
    approved_blocks: list[ApprovedBlock] = Field(default_factory=list, exclude_if=lambda blocks: not blocks)

    @model_validator(mode="after")
    def validate_selection(self) -> Self:
        if len({block.block_id for block in self.approved_blocks}) != len(self.approved_blocks):
            raise ValueError("duplicate approved block ID")
        return self


class Paper(Contract):
    paper_version_id: Text
    short_name: Text
    attribution: Attribution
    pdf: PdfSource
    license: SourceLicense
    public_reuse: PublicReuse


class CorpusManifest(Contract):
    schema_version: Literal[1]
    kind: Literal["arxiv", "fixture"]
    parser: ParserConfig
    papers: Annotated[list[Paper], Field(min_length=1)]

    def snapshot_bytes(self) -> bytes:
        return stable_json(self.model_dump(mode="json")) + b"\n"

    @model_validator(mode="after")
    def validate_sources(self) -> Self:
        if len({paper.paper_version_id for paper in self.papers}) != len(self.papers):
            raise ValueError("duplicate paper version")
        if len({paper.pdf.path for paper in self.papers}) != len(self.papers):
            raise ValueError("duplicate local PDF path")

        for paper in self.papers:
            if self.kind == "fixture":
                if paper.pdf.versioned_url is not None:
                    raise ValueError("fixture PDFs must be local")
            else:
                revision = paper.paper_version_id
                if ARXIV_REVISION.fullmatch(revision) is None:
                    raise ValueError(f"unversioned arXiv identifier: {revision}")
                if str(paper.pdf.versioned_url) != f"https://arxiv.org/pdf/{revision}":
                    raise ValueError(f"PDF URL does not match the arXiv revision: {revision}")
        return self


class SourceSpan(Contract):
    """Half-open character offsets in native block text before normalization.

    The bounding box is in PyMuPDF points from the page's top-left origin.
    All spans of a canonical block belong to its locator page.
    """

    native_block: NonnegativeInt
    start: NonnegativeInt
    end: PositiveInt
    bbox: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        x0, y0, x1, y1 = self.bbox
        if self.end <= self.start or x1 <= x0 or y1 <= y0:
            raise ValueError("source span range and bounding box must be nonempty")
        return self


class NativeLocation(Contract):
    element_id: str | None = Field(default=None, exclude_if=lambda x: x is None)
    element_range: tuple[NonnegativeInt, PositiveInt] | None = Field(default=None, exclude_if=lambda x: x is None)


class PaperLocation(NativeLocation):
    """One-based physical PDF page and original text spans."""

    kind: Literal["pdf_page"]
    value: PositiveInt
    revision: str
    source_link: str
    source_spans: Annotated[list[SourceSpan], Field(min_length=1)]


class RecordLocation(NativeLocation):
    kind: Literal["dataset_record"]
    record_id: str
    release: str | None = None
    fields: dict[str, tuple[int, int]] | None = None


class ElementLocation(Contract):
    """Raw Docling offsets are retained for diagnosis. Only verified intervals index text."""

    page: PositiveInt | None
    bbox: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    origin: Literal["TOPLEFT", "BOTTOMLEFT"] | None = None
    parser_span: tuple[int, int] | None = None
    basis: Literal["orig", "unknown"] = "unknown"
    normalized_span: tuple[NonnegativeInt, PositiveInt] | None = None
    precision: Literal["span", "element", "page", "document"]


class Element(Contract):
    element_id: Digest
    ordinal: NonnegativeInt
    section_id: Digest
    kind: str
    text: str
    page_range: tuple[PositiveInt, PositiveInt]
    parser_ref: str
    locations: list[ElementLocation]
    caption_ids: list[Digest] = Field(default_factory=list)
    eligible: bool
    warnings: list[str]


class Section(Contract):
    section_id: Digest
    ordinal: NonnegativeInt
    parent_id: Digest | None
    heading_id: Digest | None
    level: PositiveInt | None


class Inspection(Contract):
    document_id: Digest
    sha256: Digest
    page_count: PositiveInt
    extraction_id: Digest
    title: str | None
    sections: list[Section]
    elements: list[Element]
    excluded_count: NonnegativeInt
    warnings: list[str]


class LocatedSlice(Contract):
    element_id: Digest
    start: NonnegativeInt
    end: PositiveInt
    locations: Annotated[list[ElementLocation], Field(min_length=1)]


class PrivateLocation(Contract):
    kind: Literal["pdf_slices"]
    revision: Digest
    spans: Annotated[list[LocatedSlice], Field(min_length=1)]
