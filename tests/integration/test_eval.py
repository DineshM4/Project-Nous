import json
import subprocess
import sys

import pytest

from backend import context
from backend.app import fixture_provider
from backend.generation import GenerationFailure, GenerationReply
from eval import cases, run, scoring


@pytest.fixture
def fixture_inputs(comparison_index):
    import argparse

    args = argparse.Namespace(split="fixture", labels=None)
    split, selected, labels, _, _ = run.dataset(args, comparison_index)
    return split, selected[0], labels


def test_cli_scores_fixed_fixture_and_keeps_exact_traces(tmp_path, comparison_index_dir):
    def launch(command, out, *extra):
        return subprocess.run([
            sys.executable, "-m", "eval.run", command, "--split", "fixture",
            "--bundle", str(comparison_index_dir), "--out", str(out), *extra,
        ], cwd=cases.DATA.parent, check=True, capture_output=True)

    expected = scoring.fraction(8, 8)
    first, second = tmp_path / "first", tmp_path / "repeat"
    launch("retrieval", first)
    launch("retrieval", second)
    summaries = run.read(first / "summary.json")["modes"]
    assert summaries == run.read(second / "summary.json")["modes"]
    assert set(summaries) == {"dense", "hybrid", "lexical"}
    for summary in summaries.values():
        assert summary["evidence_recall_at_5"] == expected
        assert summary["complete_supplied_tasks"] == expected
        assert summary["cross_paper_coverage_at_5"] == scoring.fraction(4, 4)
    first_records = (first / "records.jsonl").read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        launch("retrieval", first)
    assert (first / "records.jsonl").read_bytes() == first_records

    out = tmp_path / "comparison"
    launch("comparison", out)
    records = list(map(json.loads, (out / "records.jsonl").read_text().splitlines()))
    assert [r["mode"] for r in records] == ["lexical", "dense"]
    expected_payload = run.read(run.FIXTURES / "complete.json")
    for record in records:
        assert record["response"] == expected_payload
        assert record["citations"] == expected and record["usage"] is None
        assert record["provider_calls"] == 1 and record["timings_ms"]["total"] >= record["timings_ms"]["generation"]
        sections = json.loads(record["supplied_context"])["papers"]
        for trace, section in zip(record["traces"], sections, strict=True):
            assert trace["supplied"] == [{"id": b["id"], "span": b["span"]} for b in section["blocks"]]
            assert all(len(hits) <= 5 for hits in trace["rankings"].values())
    assert run.read(out / "summary.json")["modes"]["dense"]["correct_abstention"] == scoring.fraction(0, 0)


def test_ranked_gold_lost_to_budget_and_multi_span_alternatives(comparison_index, fixture_inputs):
    _, case, labels = fixture_inputs
    paper = case.paper_version_ids[0]
    _, trace = context.pack_paper(comparison_index, paper, "dense", cap=70)
    assert not trace["supplied"]
    dim = "retrieval_timing"
    # One group, two alternatives. The complete ranked set covers both alternatives.
    labels[paper, dim]["groups"] = {"joint": [[(1, 1, 0, 10), (1, 2, 0, 10)], [(1, 3, 0, 10)]]}
    score = scoring.score_paper(comparison_index, trace, labels)[dim]
    assert score["indexed"] == score["ranked"] == ["joint"]
    assert score["retained"] == score["supplied"] == []
    # A lone component of the first alternative cannot satisfy the group.
    target = run.read(run.FIXTURES / "complete.json")["cells"][0]["evidence_ids"][0]
    trace["rankings"][dim] = [{"block_id": target}]
    assert scoring.score_paper(comparison_index, trace, labels)[dim]["ranked"] == []


def test_rejection_and_timeout_preserve_usage_and_denominators(comparison_index, fixture_inputs):
    _, case, labels = fixture_inputs
    key = (case.paper_version_ids[-1], "training_requirements")
    labels[key] = {"answerability": "absent", "groups": {}}

    def wrong_owner(request):
        reply = fixture_provider("invalid-citation")(request)
        return GenerationReply(reply.text, {"total_token_count": 15})

    def timeout(_):
        raise GenerationFailure("provider_timeout", {"total_token_count": 3})

    rows = [run.compare_case(comparison_index, case, "dense", provider, labels)
            for provider in (fixture_provider("abstention"), wrong_owner, timeout)]
    abstention, rejected, failed = rows
    assert [r["status"] for r in rows] == ["success", "invalid_model_output", "provider_timeout"]
    assert rejected["citations"] == scoring.fraction(7, 8)
    assert "cells" not in rejected["response"] and failed["citations"] is None
    assert abstention["cell_outcomes"]["absent/insufficient_evidence"] == 1
    summary = run.comparison_summary(rows)
    assert summary["correct_abstention"] == scoring.fraction(1, 3)
    assert summary["cell_outcomes"]["present/request_error"] == 14
    assert summary["failure_rate"] == scoring.fraction(2, 3)
    assert summary["reported_tokens"] == {"total_token_count": 18}
    assert summary["calls_without_reported_usage"] == 1

    labels[key] = {"answerability": "present", "groups": {}}
    row = run.compare_case(comparison_index, case, "dense", fixture_provider("abstention"), labels)
    assert row["cell_outcomes"]["present/insufficient_evidence"] == 1
    assert run.comparison_summary([row])["correct_abstention"] == scoring.fraction(0, 0)


def test_freeze_detects_configuration_drift_before_output(tmp_path, comparison_index_dir):
    freeze, out = tmp_path / "freeze.json", tmp_path / "run"
    args = ["retrieval", "--split", "fixture", "--out", str(out),
            "--bundle", str(comparison_index_dir), "--freeze", str(freeze)]
    run.main([*args, "--prepare-freeze"])
    assert freeze.is_file() and not out.exists()
    with pytest.raises(ValueError, match="frozen configuration"):
        run.main([*args, "--modes", "hybrid"])
    assert not out.exists()
    run.main(args)
    assert run.read(out / "config.json") == run.read(freeze)


def test_failed_retrieval_keeps_gold_in_denominator(comparison_index, fixture_inputs, monkeypatch):
    from argparse import Namespace

    split, case, labels = fixture_inputs
    pack = context.pack_paper
    def missing_paper(index, paper, mode):
        if paper == case.paper_version_ids[0]:
            raise ValueError("missing paper")
        return pack(index, paper, mode)

    monkeypatch.setattr(context, "pack_paper", missing_paper)
    records = []
    summary = run.execute(comparison_index, Namespace(split="fixture", command="retrieval"), split,
                          [case], labels, ["dense"], None, records.append)["dense"]
    assert [r["status"] for r in records] == ["local_failure", "success"]
    assert summary["evidence_recall_at_5"] == scoring.fraction(4, 8)
    assert summary["cross_paper_coverage_at_5"] == scoring.fraction(0, 4)
    assert summary["paper_failure_rate"] == scoring.fraction(1, 2)
