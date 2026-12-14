import json

import pytest

from backend import context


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
