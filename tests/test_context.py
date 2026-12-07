import json

import pytest

from backend import context
from backend.embeddings import QUERIES
from eval.score_context import evaluate, matched


@pytest.fixture
def ranked(monkeypatch):
    keys = list(QUERIES)
    lists = [["a", "x"], ["b", "a"], ["a", "c"], []]
    texts = {"a": 'hé"\\\n', "b": "猫" * 100, "x": "x", "c": "c"}

    def inspect(index, paper, dimension, mode, top_k):
        hits = []
        for rank, key in enumerate(lists[keys.index(dimension)], 1):
            block = {"block_id": key, "text": texts[key]}
            hits.append({"rank": rank, "block_id": key, "evidence": block})
        return {"candidates": hits}

    monkeypatch.setattr(context, "inspect", inspect)
    return texts


def test_round_robin_caps_exact_serialization_and_duplicate_trace(ranked):
    def block(key):
        text = ranked[key]
        return {"id": key, "span": [0, len(text)], "text": text}

    target = {"paper_version_id": "A", "blocks": [block("a"), block("x"), block("c")]}
    cap = len(context.serialize(target).encode())
    result = context.assemble(None, ["A", "B", "C"], cap=cap)
    payload = json.loads(result["context"])
    assert payload["papers"][0] == target
    assert result["input_units"] == len(result["context"].encode("utf-8"))
    for section, trace in zip(payload["papers"], result["papers"], strict=True):
        assert trace["input_units"] == len(context.serialize(section).encode()) == cap
        assert trace["supplied"] == [{"id": b["id"], "span": b["span"]} for b in section["blocks"]]
        assert [[h["decision"] for h in hits] for hits in trace["rankings"].values()] == [
            ["supplied", "supplied"], ["over_budget", "duplicate"], ["duplicate", "supplied"], []]
    smaller, _ = context.pack_paper(None, "A", "lexical", cap-1)
    assert [b["id"] for b in smaller["blocks"]] == ["a", "x"]


def test_rank_one_from_every_dimension_precedes_rank_two(ranked):
    section, _ = context.pack_paper(None, "A", "dense")
    assert [b["id"] for b in section["blocks"]] == ["a", "b", "x", "c"]


def test_empty_paper_and_total_request_limits(ranked):
    empty = {"paper_version_id": "A", "blocks": []}
    cap = context.units(context.serialize(empty))
    section, trace = context.pack_paper(None, "A", "hybrid", cap)
    assert section == empty and trace["supplied"] == []
    with pytest.raises(ValueError, match="envelope"):
        context.pack_paper(None, "A", "hybrid", cap-1)
    text = "a" * (context.REQUEST_LIMIT - context.OUTPUT_LIMIT)
    assert context.check_request(text, context.OUTPUT_LIMIT) == len(text)
    with pytest.raises(ValueError, match="combined"):
        context.check_request(text + "x", context.OUTPUT_LIMIT)
    for allocation in [0, context.OUTPUT_LIMIT+1, True]:
        with pytest.raises(ValueError, match="output token"):
            context.check_request("", allocation)


@pytest.mark.parametrize("papers", [[], ["A"], ["A", "A"], list("ABCD")])
def test_invalid_comparisons(papers):
    with pytest.raises(ValueError, match="distinct"):
        context.assemble(None, papers)


def test_requirement_groups_and_holdout_guard():
    groups = {"joined": [["a", "b"]], "equivalents": [["b"], ["c"]]}
    assert matched(groups, {"a", "c"}) == {"equivalents"}
    assert matched(groups, {"a", "b", "c"}) == set(groups)
    with pytest.raises(ValueError, match="development"):
        evaluate(None, {"papers": {"held-out": {}}}, {"development": ["dev"], "final": ["held-out"]})


@pytest.mark.parametrize("groups", [{}, {"g": []}, {"g": [[]]}, {"g": [["missing"]]}])
def test_incomplete_labels_cannot_count_as_hits_or_misses(groups):
    from types import SimpleNamespace

    labels = {"blocks_sha256": "dev", "papers": {"A": dict.fromkeys(QUERIES, groups)},
              "required_source_ranges": {"A": {}}}
    index = SimpleNamespace(metadata={"blocks_sha256": "dev"})
    with pytest.raises(ValueError, match="evidence group"):
        evaluate(index, labels, {"development": ["A"], "final": []})


def test_supplied_tearag_second_stage_passage_satisfies_training_group():
    from pathlib import Path

    labels = json.loads((Path(__file__).resolve().parents[1] / "eval/development_evidence.json").read_bytes())
    paper = "2511.05385v2"
    groups = labels["papers"][paper]["training_requirements"]
    assert labels["required_source_ranges"][paper]["13:10"] == [0, 972]
    assert matched(groups, {"13:10"}) == {"SFT followed by process preference optimization"}
