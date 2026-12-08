import json

import pytest

from backend import context, indexing
from backend.evidence import validate_model_output
from backend.schemas import ComparisonInput, ComparisonResult, ErrorEnvelope
from ingestion.cli import build_bundle


FIXTURES = indexing.ROOT / "tests/fixtures/comparisons"
REQUEST_ID = "fixture-invalid-output-001"


def payload(name):
    return json.loads((FIXTURES / f"{name}.json").read_bytes())


def generated(response):
    return {key: response[key] for key in ("cells", "synthesis")}


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    folder = tmp_path_factory.mktemp("evidence")
    manifest = FIXTURES / "sources/manifest.json"
    build_bundle(manifest, folder / "corpus", root=indexing.ROOT)
    indexing.build_index(folder / "corpus/blocks.jsonl", folder / "index", "fixture", fixture_manifest=manifest)
    with indexing.open_index(folder / "index") as opened:
        yield opened


@pytest.fixture
def request_input():
    return ComparisonInput(paper_version_ids=payload("complete")["paper_version_ids"])


@pytest.fixture
def packed(index, request_input):
    return context.assemble(index, request_input.paper_version_ids)["context"]


def resolve(index, request_input, packed, output):
    return validate_model_output(index, request_input, supplied_context=packed,
                                 model_output=json.dumps(output), request_id=REQUEST_ID)


def assert_error(result):
    assert isinstance(result, ErrorEnvelope)
    assert result.model_dump(mode="json") == payload("error")


@pytest.mark.parametrize("name", ["complete", "abstention"])
def test_resolved_fixture_matches_published_response(index, request_input, packed, name):
    expected = payload(name)
    if name == "abstention":
        # Withhold Beta's training passage, keeping the other supplied blocks intact.
        withheld = payload("complete")["cells"][-1]["evidence_ids"][0]
        sections = json.loads(packed)
        beta = sections["papers"][1]
        beta["blocks"] = [b for b in beta["blocks"] if b["id"] != withheld]
        packed = context.serialize(sections)
    result = resolve(index, request_input, packed, generated(expected))
    assert isinstance(result, ComparisonResult)
    assert result.model_dump(mode="json") == expected


def test_partial_span_and_reused_citation(index, request_input, packed):
    output = generated(payload("complete"))
    ref = output["cells"][0]["evidence_ids"][0]
    output["cells"][1]["evidence_ids"] = [ref]
    sections = json.loads(packed)
    block = next(b for b in sections["papers"][0]["blocks"] if b["id"] == ref)
    original = block["text"]
    start, end = 5, len(original) - 1
    block.update(span=[start, end], text=original[start:end])
    result = resolve(index, request_input, context.serialize(sections), output)
    assert isinstance(result, ComparisonResult)
    records = [e for e in result.evidence if e.block_id == ref]
    assert len(records) == 1
    assert records[0].span == (start, end)
    assert records[0].excerpt == original[start:end]
    assert len(result.evidence) == 7


def test_ranked_canonical_id_dropped_by_budget_fails_entire_comparison(index, request_input):
    full = payload("complete")
    limited = context.assemble(index, request_input.paper_version_ids, cap=330)
    ranked = limited["papers"][0]["rankings"]
    dropped = {hit["block_id"] for hits in ranked.values() for hit in hits if hit["decision"] == "over_budget"}
    target = next(c for c in full["cells"] if c["evidence_ids"][0] in dropped)
    ref = target["evidence_ids"][0]
    assert index.db.execute("SELECT 1 FROM blocks WHERE block_id = ?", (ref,)).fetchone()
    assert ref not in limited["context"]

    # Isolate one invalid citation among seven valid abstentions.
    cells = [{**{k: c[k] for k in ("cell_id", "paper_version_id", "dimension_id")},
              "status": "insufficient_evidence", "reason": "Insufficient supplied evidence."}
             for c in full["cells"]]
    cells[full["cells"].index(target)] = target
    output = {"cells": cells, "synthesis": [{"claim": target["claim"], "cell_ids": [target["cell_id"]]}]}
    assert_error(resolve(index, request_input, limited["context"], output))


@pytest.mark.parametrize("change", [
    {"evidence_ids": []}, {"evidence_ids": ["0" * 64]}, {"source_link": "invented.pdf#page=1"},
    {"excerpt": "invented"}, {"span": [0, 1]}, {"status": "unknown"},
])
def test_invalid_model_cell_discards_all_results(index, request_input, packed, change):
    output = generated(payload("complete"))
    output["cells"][0].update(change)
    assert_error(resolve(index, request_input, packed, output))


def test_valid_id_from_other_selected_paper_is_rejected(index, request_input, packed):
    output = generated(payload("complete"))
    output["cells"][0]["evidence_ids"] = output["cells"][-1]["evidence_ids"]
    assert_error(resolve(index, request_input, packed, output))


@pytest.mark.parametrize("change", ["missing", "duplicate"])
def test_invalid_grid_is_one_error(index, request_input, packed, change):
    output = generated(payload("complete"))
    if change == "missing":
        output["cells"].pop()
    else:
        output["cells"][-1] = output["cells"][0]
    assert_error(resolve(index, request_input, packed, output))


@pytest.mark.parametrize("links", [[], ["missing"], ["alpha.retrieval_timing", "beta.training_requirements"]])
def test_synthesis_checks_every_link_after_cells(index, request_input, packed, links):
    output = generated(payload("abstention"))
    output["synthesis"][0]["cell_ids"] = links
    assert_error(resolve(index, request_input, packed, output))


def test_provider_cannot_supply_public_evidence(index, request_input, packed):
    assert_error(resolve(index, request_input, packed, payload("complete")))


def test_invalid_json_is_one_error(index, request_input, packed):
    result = validate_model_output(index, request_input, supplied_context=packed,
                                   model_output='{"cells": [', request_id=REQUEST_ID)
    assert_error(result)


@pytest.mark.parametrize("change", [{"text": "altered"}, {"span": [-1, 2]}, {"span": [0, 10000]}])
def test_inconsistent_server_context_is_a_local_failure(index, request_input, packed, change):
    sections = json.loads(packed)
    sections["papers"][0]["blocks"][0].update(change)
    with pytest.raises(ValueError, match="supplied"):
        resolve(index, request_input, context.serialize(sections), generated(payload("complete")))


def test_one_unresolved_id_among_valid_citations_discards_result(index, request_input, packed):
    output = generated(payload("complete"))
    output["cells"][0]["evidence_ids"].append("0" * 64)
    assert_error(resolve(index, request_input, packed, output))


def test_context_must_belong_to_this_request(index, request_input, packed):
    different = ComparisonInput(paper_version_ids=[request_input.paper_version_ids[0], "other-v1"])
    with pytest.raises(ValueError, match="request"):
        resolve(index, different, packed, generated(payload("complete")))


def test_context_cannot_move_a_passage_between_papers(index, request_input, packed):
    sections = json.loads(packed)
    alpha, beta = sections["papers"]
    alpha["blocks"].append(beta["blocks"].pop())
    with pytest.raises(ValueError, match="selected paper"):
        resolve(index, request_input, context.serialize(sections), generated(payload("complete")))
