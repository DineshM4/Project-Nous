"""Version 1 service input and public comparison payloads, independent of HTTP."""

from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from ingestion.contracts import Contract, Digest, NonnegativeInt, PageLocator, PositiveInt, Text

from .embeddings import QUERIES


DimensionId = Literal["retrieval_timing", "retrieval_unit", "evidence_use", "training_requirements"]


class ComparisonInput(Contract):
    paper_version_ids: Annotated[list[Text], Field(min_length=2, max_length=3)]

    @field_validator("paper_version_ids")
    @classmethod
    def distinct_papers(cls, papers: list[str]) -> list[str]:
        if len(set(papers)) != len(papers):
            raise ValueError("select distinct paper versions")
        return papers


class Cell(Contract):
    cell_id: Text
    paper_version_id: Text
    dimension_id: DimensionId


class SupportedCell(Cell):
    status: Literal["supported"]
    claim: Text
    evidence_ids: Annotated[list[Digest], Field(min_length=1)]


class InsufficientEvidenceCell(Cell):
    status: Literal["insufficient_evidence"]
    reason: Text


class EvidenceRecord(Contract):
    block_id: Digest
    paper_version_id: Text
    span: tuple[NonnegativeInt, PositiveInt]
    excerpt: str
    locator: PageLocator
    source_link: Text

    @model_validator(mode="after")
    def check_excerpt_and_page(self) -> Self:
        # The context builder counts Unicode code points and excludes the end offset.
        start, end = self.span
        if not self.excerpt.strip() or end - start != len(self.excerpt):
            raise ValueError("excerpt length must match the supplied character span")
        source, _, page = self.source_link.partition("#page=")
        if not source or page != str(self.locator.value):
            raise ValueError("source link must match the physical PDF page")
        return self


class SynthesisClaim(Contract):
    claim: Text
    cell_ids: Annotated[list[Text], Field(min_length=1)]


ComparisonCell = Annotated[SupportedCell | InsufficientEvidenceCell, Field(discriminator="status")]


class GeneratedComparison(Contract):
    """Only these fields may come from the generation provider."""

    cells: list[ComparisonCell]
    synthesis: list[SynthesisClaim] | None = None


class ComparisonResult(ComparisonInput):
    schema_version: Literal[1]
    cells: list[ComparisonCell]
    evidence: list[EvidenceRecord]
    synthesis: list[SynthesisClaim] | None = None

    @model_validator(mode="after")
    def check_matrix(self) -> Self:
        expected = {(paper, dimension) for paper in self.paper_version_ids for dimension in QUERIES}
        actual = {(cell.paper_version_id, cell.dimension_id) for cell in self.cells}
        if actual != expected or len(self.cells) != len(expected):
            raise ValueError("expected exactly one cell per selected paper and dimension")
        if len({cell.cell_id for cell in self.cells}) != len(self.cells):
            raise ValueError("duplicate cell ID")

        owners = {source.block_id: source.paper_version_id for source in self.evidence}
        if len(owners) != len(self.evidence) or not set(owners.values()).issubset(self.paper_version_ids):
            raise ValueError("evidence must have unique block IDs and belong to selected papers")

        supported_ids = set()
        for cell in self.cells:
            if isinstance(cell, SupportedCell):
                if any(owners.get(ref) != cell.paper_version_id for ref in cell.evidence_ids):
                    raise ValueError("citation must resolve to evidence from the cell's paper")
                supported_ids.add(cell.cell_id)
        for item in self.synthesis or []:
            if not supported_ids.issuperset(item.cell_ids):
                raise ValueError("synthesis must reference supported cells")
        return self


class ComparisonError(Contract):
    code: Literal[
        "invalid_request", "rate_limited", "provider_timeout", "provider_refusal",
        "provider_failure", "invalid_model_output", "service_unavailable",
    ]
    request_id: Text


class ErrorEnvelope(Contract):
    schema_version: Literal[1]
    error: ComparisonError


ComparisonResponse = ComparisonResult | ErrorEnvelope
