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


def test_search_budget_counts_exact_utf8_envelope_and_full_spans():
    text = '猫 café "quoted"\\\n'
    hits = [{"passage_id": "a", "rank": 1, "text": text},
            {"passage_id": "b", "rank": 2, "text": "😀"}]
    blocks = [{"id": h["passage_id"], "text": h["text"], "span": [0, len(h["text"])]} for h in hits]
    size = len(json.dumps({"blocks": blocks}, ensure_ascii=False, separators=(",", ":")).encode())
    exact = context.pack_ranked(hits, size)
    assert json.loads(exact.serialized) == {"blocks": blocks}
    assert exact.used_bytes == len(exact.serialized.encode()) == size
    assert exact.supplied_ids == ["a", "b"]
    assert exact.decisions[0].span == (0, len(text))
    assert exact.decisions[1].span == (0, 1)

    short = context.pack_ranked(hits, size - 1)
    assert short.supplied_ids == ["a"]
    last = short.decisions[-1]
    assert last.trial_bytes == size and last.bytes_before == short.used_bytes
    assert last.decision == "over_budget" and last.span is None
    assert short.used_bytes == len(short.serialized.encode())


def test_search_skips_oversized_hits_and_deduplicates_by_id():
    hits = [{"passage_id": key, "rank": i, "text": text} for i, (key, text) in enumerate(
        [("large", "猫" * 100), ("a", "ok"), ("a", "ok"), ("b", "ok")], 1)]
    packed = context.pack_ranked(hits, 120)
    assert packed.supplied_ids == ["a", "b"]
    assert [d.decision for d in packed.decisions] == ["over_budget", "supplied", "duplicate", "supplied"]
    assert packed.decisions[0].bytes_before == packed.decisions[1].bytes_before
    assert packed.decisions[2].trial_bytes is None
    assert packed.decisions[2].bytes_before == packed.decisions[3].bytes_before
    assert packed.used_bytes == len(packed.serialized.encode())


def test_search_distinguishes_empty_ranking_from_empty_selection():
    cap = len(b'{"blocks":[]}')
    empty = context.pack_ranked([], cap)
    excluded = context.pack_ranked([{"passage_id": "x", "rank": 1, "text": "a"}], cap)
    assert empty.serialized == excluded.serialized == '{"blocks":[]}'
    assert empty.supplied_ids == excluded.supplied_ids == []
    assert empty.decisions == []
    assert excluded.decisions[0].decision == "over_budget"
    for bad in (cap - 1, 32769, True):
        with pytest.raises(ValueError):
            context.pack_ranked([], bad)
