"""Resolve a generated matrix against the exact context sent for one comparison."""

import json

from pydantic import ValidationError

from ingestion.contracts import CanonicalBlock

from .indexing import Index
from .schemas import (
    ComparisonError, ComparisonInput, ComparisonResponse, ComparisonResult, ErrorEnvelope,
    EvidenceRecord, GeneratedComparison, SupportedCell,
)


def _supplied_evidence(index: Index, request: ComparisonInput, context: str) -> dict[str, EvidenceRecord]:
    """Read the serialized prompt evidence. Rankings may contain blocks the model never saw."""
    packed = json.loads(context)
    papers = packed["papers"]
    if packed["version"] != 1 or [p["paper_version_id"] for p in papers] != request.paper_version_ids:
        raise ValueError("supplied context does not match the comparison request")

    supplied = {}
    for paper in papers:
        owner = paper["paper_version_id"]
        for passage in paper["blocks"]:
            key = passage["id"]
            if key in supplied:
                raise ValueError("ambiguous supplied block ID")
            row = index.db.execute(
                "SELECT canonical FROM blocks WHERE block_id = ? AND paper_version_id = ?", (key, owner)
            ).fetchone()
            if row is None:
                raise ValueError("supplied block missing from the selected paper")
            block = CanonicalBlock.model_validate_json(row[0])
            if (block.block_id, block.paper_version_id) != (key, owner):
                raise ValueError("canonical block identity mismatch")

            start, end = passage["span"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(block.text):
                raise ValueError("invalid supplied character span")
            excerpt = block.text[start:end]
            if excerpt != passage["text"]:
                raise ValueError("supplied text differs from the canonical span")
            supplied[key] = EvidenceRecord(
                block_id=key, paper_version_id=owner, span=(start, end), excerpt=excerpt,
                locator=block.locator, source_link=block.source_link,
            )
    return supplied


def validate_model_output(
    index: Index, request: ComparisonInput, *, supplied_context: str, model_output: str, request_id: str,
) -> ComparisonResponse:
    """Validate raw provider JSON. Local context/index failures propagate separately."""
    supplied = _supplied_evidence(index, request, supplied_context)
    try:
        generated = GeneratedComparison.model_validate_json(model_output, strict=True)
        cited = dict.fromkeys(
            ref for cell in generated.cells if isinstance(cell, SupportedCell) for ref in cell.evidence_ids
        )
        # The public contract checks every citation against these records before checking synthesis.
        return ComparisonResult(
            schema_version=1, paper_version_ids=request.paper_version_ids, cells=generated.cells,
            evidence=[supplied[ref] for ref in cited if ref in supplied], synthesis=generated.synthesis,
        )
    except ValidationError:
        return ErrorEnvelope(schema_version=1, error=ComparisonError(code="invalid_model_output", request_id=request_id))
