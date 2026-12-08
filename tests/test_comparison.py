import json
from pathlib import Path
from typing import get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from backend.embeddings import QUERIES
from backend.schemas import (
    ComparisonInput, ComparisonResponse, ComparisonResult, DimensionId, ErrorEnvelope,
    EvidenceRecord, InsufficientEvidenceCell,
)


FIXTURES = Path(__file__).parent / "fixtures" / "comparisons"
RESPONSE = TypeAdapter(ComparisonResponse)


def payload(name):
    return json.loads((FIXTURES / f"{name}.json").read_bytes())


@pytest.mark.parametrize("name,model", [
    ("complete", ComparisonResult), ("abstention", ComparisonResult), ("error", ErrorEnvelope),
])
def test_wire_fixtures_round_trip(name, model):
    result = RESPONSE.validate_json((FIXTURES / f"{name}.json").read_bytes())
    assert type(result) is model
    assert result.model_dump(mode="json") == payload(name)
    if isinstance(result, ComparisonResult):
        assert len(result.cells) == 8
        missing = [c for c in result.cells if isinstance(c, InsufficientEvidenceCell)]
        assert [c.cell_id for c in missing] == (["beta.training_requirements"] if name == "abstention" else [])
    else:
        assert result.error.code == "invalid_model_output"


def test_three_papers_can_return_twelve_abstentions_without_synthesis():
    assert set(get_args(DimensionId)) == set(QUERIES)
    papers = ["alpha", "beta", "gamma"]
    cells = [
        dict(cell_id=f"{paper}.{dim}", paper_version_id=paper, dimension_id=dim,
             status="insufficient_evidence", reason="No relevant passage supplied.")
        for paper in papers for dim in QUERIES
    ]
    result = ComparisonResult(schema_version=1, paper_version_ids=papers, cells=cells, evidence=[])
    assert len(result.cells) == 12
    assert result.synthesis is None


@pytest.mark.parametrize("papers", [["one"], ["one", "two", "three", "four"], ["one", "one"], ["one", " "]])
def test_invalid_selection(papers):
    with pytest.raises(ValidationError):
        ComparisonInput(paper_version_ids=papers)


def test_dimensions_are_server_owned():
    with pytest.raises(ValidationError):
        ComparisonInput(paper_version_ids=["alpha", "beta"], dimensions=["accuracy"])


def test_missing_cell_is_rejected():
    data = payload("complete")
    data["cells"].pop()
    with pytest.raises(ValidationError):
        ComparisonResult.model_validate(data)


@pytest.mark.parametrize("changes", [
    {"dimension_id": "retrieval_unit"},  # Correct cell count, repeated pair.
    {"cell_id": "alpha.retrieval_unit"},
    {"paper_version_id": "elsewhere"},
    {"dimension_id": "accuracy"},
    {"evidence_ids": []},
    {"evidence_ids": ["0" * 64]},
    {"claim": " "},
])
def test_invalid_supported_cell(changes):
    data = payload("complete")
    data["cells"][0].update(changes)
    with pytest.raises(ValidationError):
        ComparisonResult.model_validate(data)


def test_citation_to_another_selected_paper_is_rejected():
    data = payload("complete")
    data["cells"][0]["evidence_ids"] = data["cells"][-1]["evidence_ids"]
    with pytest.raises(ValidationError):
        ComparisonResult.model_validate(data)


def test_duplicate_block_id_is_ambiguous():
    data = payload("complete")
    data["evidence"].append(data["evidence"][0])
    with pytest.raises(ValidationError):
        ComparisonResult.model_validate(data)


@pytest.mark.parametrize("changes", [
    {"claim": "Unsupported training claim"}, {"evidence_ids": ["0" * 64]}, {"reason": " "},
])
def test_invalid_abstention(changes):
    data = payload("abstention")
    data["cells"][-1].update(changes)
    with pytest.raises(ValidationError):
        ComparisonResult.model_validate(data)


@pytest.mark.parametrize("links", [[], ["beta.training_requirements"], ["no-such-cell"]])
def test_synthesis_requires_resolved_supported_cells(links):
    data = payload("abstention")
    data["synthesis"][0]["cell_ids"] = links
    with pytest.raises(ValidationError):
        ComparisonResult.model_validate(data)


def test_excerpt_uses_character_offsets_and_keeps_original_whitespace():
    source = payload("complete")["evidence"][0]
    source.update(excerpt=" é ", span=[4, 7])
    assert EvidenceRecord.model_validate(source).excerpt == " é "
    with pytest.raises(ValidationError):
        EvidenceRecord.model_validate({**source, "span": [4, 8]})
    with pytest.raises(ValidationError):
        EvidenceRecord.model_validate({**source, "source_link": "source.pdf#page=99"})


@pytest.mark.parametrize("field", ["cells", "evidence", "synthesis"])
def test_error_envelope_rejects_partial_results(field):
    with pytest.raises(ValidationError):
        RESPONSE.validate_python({**payload("error"), field: []})
