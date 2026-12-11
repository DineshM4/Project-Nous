import json

import pytest

from backend import indexing, smoke
from backend.generation import GenerationFailure, GenerationReply
from backend.schemas import ComparisonInput


def test_offline_walkthrough_rebuilds_index_and_checks_all_outcomes(capsys):
    assert smoke.main(["fixture"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "offline_fixture" and result["complete_cells"] == 8
    assert result["abstention"]["status"] == "insufficient_evidence"
    assert result["invalid_citation"]["error"]["code"] == "invalid_model_output"
    assert result["provider_error"]["error"]["code"] == "provider_timeout"
    source, _, page = result["example"]["source_link"].partition("#page=")
    assert (indexing.ROOT / source).is_file() and int(page) == result["example"]["locator"]["value"]


@pytest.fixture
def sample(comparison_index, monkeypatch):
    matrix = json.loads((smoke.FIXTURES / "complete.json").read_bytes())
    selection = ComparisonInput(paper_version_ids=matrix["paper_version_ids"])
    monkeypatch.setattr(smoke, "LIVE_SELECTION", selection)
    blocks = {key: json.loads(data) for key, data in comparison_index.db.execute("SELECT block_id, canonical FROM blocks")}
    generated = {key: matrix[key] for key in ("cells", "synthesis")}
    return comparison_index, blocks, generated


def test_live_trace_retains_only_reference_data_and_usage(sample):
    index, blocks, generated = sample
    calls = []
    def provider(request):
        calls.append(request)
        return GenerationReply(json.dumps(generated), {"total_token_count": 42})
    report = smoke.live_sample(index, blocks, provider, "test-run")
    assert len(calls) == report["provider_calls"] == 1
    assert report["status"] == "success" and report["reported_usage"] == {"total_token_count": 42}
    assert len(report["cells"]) == 8
    supplied = {b["block_id"]: b for b in report["supplied"]}
    for cell in report["cells"]:
        assert all(supplied[key]["paper_version_id"] == cell["paper_version_id"] for key in cell["evidence_ids"])
    serialized = json.dumps(report)
    assert all(block["text"] not in serialized for block in blocks.values())
    assert calls[0].system_instruction not in serialized


@pytest.mark.parametrize("change", ["missing", "text", "owner"])
def test_unapproved_material_stops_before_dispatch(sample, change):
    index, blocks, generated = sample
    source = generated["cells"][0]["evidence_ids"][0]
    if change == "missing":
        del blocks[source]
    elif change == "text":
        blocks[source]["text"] = "unapproved"
    else:
        blocks[source]["paper_version_id"] = "unapproved"
    report = smoke.live_sample(index, blocks, lambda _: pytest.fail("unexpected call"), "test-run")
    assert report["status"] == "local_failure" and report["provider_calls"] == 0


@pytest.mark.parametrize("code", ["provider_timeout", "invalid_model_output"])
def test_error_trace_preserves_unknown_usage(sample, code):
    index, blocks, _ = sample
    def failed(_):
        raise GenerationFailure(code)
    report = smoke.live_sample(index, blocks, failed, "test-run")
    assert report["status"] == code and report["provider_calls"] == 1
    assert report["reported_usage"] is None and "cells" not in report



def test_live_check_rejects_different_source_manifest_before_credentials(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus/manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="corpus manifest differs"):
        smoke.main(["live-check", "--data-root", str(tmp_path)])
