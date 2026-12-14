"""Version 1 inputs and canonical evidence for the offline PDF pipeline."""

import json
import re
from hashlib import sha256
from pathlib import PurePosixPath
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


MAX_BLOCK_UTF8_BYTES = 2048
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
NonnegativeInt = Annotated[int, Field(strict=True, ge=0)]
ReusePermission = Literal["pending", "allowed", "excluded"]
ARXIV_REVISION = re.compile(r"\d{4}\.\d{4,5}v[1-9]\d*")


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
    pin: PdfPin | None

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
                if paper.pdf.versioned_url is not None or paper.pdf.pin is None:
                    raise ValueError("fixture PDFs must be local and checksummed")
            else:
                revision = paper.paper_version_id
                if ARXIV_REVISION.fullmatch(revision) is None:
                    raise ValueError(f"unversioned arXiv identifier: {revision}")
                if str(paper.pdf.versioned_url) != f"https://arxiv.org/pdf/{revision}":
                    raise ValueError(f"PDF URL does not match the arXiv revision: {revision}")
        return self


class PageLocator(Contract):
    """The physical PDF page, counted from one."""

    kind: Literal["pdf_page"]
    value: PositiveInt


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


class PaperLocation(PageLocator):
    revision: str
    source_link: str
    source_spans: Annotated[list[SourceSpan], Field(min_length=1)]


class RecordLocation(Contract):
    kind: Literal["dataset_record"]
    record_id: str
    release: str | None = None
    fields: dict[str, tuple[int, int]] | None = None


class CanonicalBlock(Contract):
    """Block identity binds the paper, PDF checksum, parser configuration, and ordinal.

    The content hash separately commits to the normalized UTF-8 text.
    """

    block_id: Digest
    paper_version_id: Text
    text: Annotated[str, StringConstraints(min_length=1)]
    content_sha256: Digest
    ordinal: NonnegativeInt
    section_path: list[Text] | None = None
    locator: PageLocator
    parser_version: Text
    source_link: Text
    source_spans: Annotated[list[SourceSpan], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_text_and_locator(self) -> Self:
        encoded = self.text.encode("utf-8")
        if len(encoded) > MAX_BLOCK_UTF8_BYTES:
            raise ValueError("canonical text exceeds the block byte limit")
        digest = sha256(encoded).hexdigest()
        if not self.text.strip() or digest != self.content_sha256:
            raise ValueError("content hash must match nonempty canonical text")
        source, _, page = self.source_link.partition("#page=")
        if not source or page != str(self.locator.value):
            raise ValueError("source link must match the physical PDF page")
        return self
