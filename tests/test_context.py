import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest
from tests.synthetic import local_client

from backend import context, evidence, indexing, retrieval, snapshot, token_windows
from backend.app import create_app
from ingestion.contracts import digest


@pytest.fixture
def make_pool():
    """Use the v3 schema with controlled element ranges and a bounded parent."""
    with closing(sqlite3.connect(":memory:")) as db:
        def make(parts, *, sections=None, ordinals=None, pages=None, cuts=None, revision="a"):
            source = {"dataset_id": "toy"}
            doc = digest(revision)
            rows = snapshot.tables()
            header = {"sha256": doc, "extraction_id": digest("parser")}
            rows["documents"].append((doc, "{}", json.dumps(header)))
            sections = sections or ["one"] * len(parts)
            for i, section in enumerate(dict.fromkeys(sections)):
                rows["sections"].append((section, doc, i, None, None, None))
            for i, text in enumerate(parts):
                eid = digest(i)
                page = pages[i] if pages else 1
                details = json.dumps({"eligible": True, "page_range": [page, page]})
                rows["elements"].append((eid, doc, ordinals[i] if ordinals else i, sections[i], "text", text, details))
                rows["locations"].append((eid, 0, json.dumps(dict(page=page, precision="page"))))
            cuts = cuts or [(i, 0, len(t)) for i, t in enumerate(parts)]
            rows["parents"].append(("p", doc, None, "group", 0, len(cuts) - 1, 50))
            hits = []
            for i, (element, start, end) in enumerate(cuts):
                key = str(i)
                text = parts[element][start:end]
                rows["chunks"].append((i + 1, key, doc, i, "p", 3, digest(text), text))
                rows["chunk_spans"].append((key, 0, digest(element), start, end))
                hits.append(dict(rank=i + 1, passage_id=key, text=text))
            snapshot.write_database_rows(db, rows)
            index = indexing.SearchIndex(db, {"source": source})
            return evidence.Sources(index, [h["passage_id"] for h in hits], "parent"), hits
        yield make


def test_union_overlap_adjacency_disjoint_and_stable_ids(make_pool, toy_counter):
    raw = '猫 café "quoted"\\\n😀 tail.'
    sources, hits = make_pool([raw], cuts=[(0, 0, 6), (0, 4, 10), (0, 10, 13), (0, 15, len(raw))])
    full = context.pack_ranked(sources, hits, 1024)
    first, last = full.evidence
    assert [first.text, last.text] == [raw[:13], raw[15:]]
    assert first.match_ids == ["0", "1", "2"] and first.context_only == []
    assert full.decisions[1].attempts[0].added == [evidence.Slice(digest(0), 6, 10)]
    assert [d.evidence_id for d in full.decisions] == [first.id] * 3 + [last.id]
    reverse = context.pack_ranked(sources, hits[::-1], 1024)
    assert [e.id for e in reverse.evidence] == [last.id, first.id]
    assert full.used_tokens == len(toy_counter.encode(full.serialized, add_special_tokens=True).ids)
    for item in full.evidence:
        assert item.text == "\n".join(sources.elements[s.element_id].text[s.start:s.end] for s in item.spans)
    sources.identities[sources.document(first.spans)] = (digest("new revision"), digest("parser"))
    assert sources.project(first.spans)["id"] != first.id


def test_anchor_first_parent_fallback_and_rollback(make_pool, toy_counter):
    parts = ["left", "central", "right " * 40, "last"]
    sources, hits = make_pool(parts)
    anchors = [hits[1], hits[3]]
    full = context.pack_ranked(sources, anchors, 1024, "parent")
    item, = full.evidence
    assert item.text == "\n".join(parts) and item.match_ids == ["1", "3"]
    assert [s.element_id for s in item.context_only] == [digest(0), digest(2)]
    assert all(d.evidence_id == item.id for d in full.decisions)
    cores = context.pack_ranked(sources, anchors, 1024)
    tight = context.pack_ranked(sources, anchors, cores.used_tokens, "parent")
    assert tight.serialized == cores.serialized
    assert tight.decisions[0].attempts[1].reason == "over_budget"
    assert tight.decisions[0].attempts[1].added == []
    cap = tight.decisions[0].attempts[3].trial_tokens
    reduced = context.pack_ranked(sources, anchors, cap, "parent")
    assert [e.text for e in reduced.evidence] == ["left\ncentral", "last"]
    assert reduced.decisions[0].attempts[-1].reason == "reduced"
    assert reduced.used_tokens == cap
    assert context.pack_ranked(sources, anchors, cap - 1, "parent").serialized == cores.serialized


@pytest.mark.parametrize("barrier", [dict(sections=["a", "b"]), dict(ordinals=[0, 2]), dict(pages=[1, 2])])
@pytest.mark.parametrize("expansion", ["neighbors", "parent"])
def test_never_join_or_expand_across_barriers(make_pool, toy_counter, barrier, expansion):
    sources, hits = make_pool(["first", "last"], **barrier)
    packed = context.pack_ranked(sources, hits, 1024, expansion)
    assert [e.text for e in packed.evidence] == ["first", "last"]
    for step in packed.decisions:
        expected = ["missing_parent"] if expansion == "parent" else []
        assert [a.reason for a in step.attempts[1:]] == expected + ["missing_neighbor", "missing_neighbor"]


def test_skip_oversized_exact_cap_and_duplicate_sources(make_pool, toy_counter):
    sources, hits = make_pool(["large " * 100, "same", "same"])
    exact = context.pack_ranked(sources, hits[1:2], 1024).used_tokens
    packed = context.pack_ranked(sources, hits, exact)
    assert packed.used_tokens == exact and packed.supplied_ids == ["1"]
    assert [d.decision for d in packed.decisions] == ["over_budget", "supplied", "duplicate"]
    assert packed.decisions[-1].duplicate_of == "1" and packed.decisions[-1].evidence_id is None
    short = context.pack_ranked(sources, hits, exact - 1)
    assert short.evidence == [] and short.decisions[1].attempts[0].trial_tokens == exact
    empty = context.pack_ranked(sources, [], 10)
    assert empty.serialized == short.serialized == '{"blocks":[]}' and not empty.decisions


def test_invalid_counter_cannot_poison_later_requests(monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    monkeypatch.setattr(token_windows, "_file_tokenizer", lambda spec: tok)
    context.counter.cache_clear()
    with pytest.raises(ValueError, match="envelope count"):
        context.counter()
    assert context.counter.cache_info().currsize == 0


def test_offline_counter_absent_still_ranks(lexical_bundle, monkeypatch):
    def missing():
        raise ValueError("missing tokenizer")

    monkeypatch.setattr(context, "counter", missing)
    with local_client(create_app({"fixture": lexical_bundle})) as api:
        response = api.post("/search", json=dict(bundle_alias="fixture", query="retrieval"))
    data = response.json()
    assert response.status_code == 200 and data["results"]
    packed = data["context"]
    assert packed["status"] == "counter_unavailable" and packed["used_tokens"] is packed["serialized"] is None
    assert not packed["evidence"] and all(d["decision"] == "counter_unavailable" for d in packed["decisions"])


def test_mmr_endpoints_and_rank_tie():
    matrix = np.array([[.8, .6], [1., 0.], [-1., 0.]], dtype=np.float32)
    hits = [{"passage_id": key} for key in "abc"]
    assert retrieval.mmr_order(matrix, matrix[1:2], hits, 1.) == ["b", "a", "c"]
    assert retrieval.mmr_order(matrix, matrix[1:2], hits, 0.) == ["a", "c", "b"]


@pytest.mark.optional
def test_real_counter_recounts_whole_escaped_envelope(lexical_bundle):
    try:
        tokenizer = token_windows.TokenBudget.for_model("minilm").tokenizer
    except ValueError as exc:
        if "Missing pinned" in str(exc):
            pytest.skip("requires cached MiniLM tokenizer")
        raise
    with indexing.open_index(lexical_bundle) as index:
        query = "training inference plain text passages"
        wide = context.search_with_context(index, query, top_k=5)
        tight = context.search_with_context(index, query, top_k=5, context_tokens=83)
        assert wide["results"] == tight["results"]
        for run, count, used in [(wide, 5, 372), (tight, 1, 83)]:
            ctx = run["context"]
            assert len(ctx.evidence) == count
            assert len(tokenizer.encode(ctx.serialized, add_special_tokens=True).ids) == ctx.used_tokens == used
        for cap in (9, 32769, True, 10.5):
            with pytest.raises(ValueError):
                context.search_with_context(index, query, context_tokens=cap)


def test_bridge_resolves_all_final_links_and_fully_covered_match(make_pool, toy_counter):
    sources, hits = make_pool(["ABCDEFGHIJ"], cuts=[(0, 0, 3), (0, 2, 8), (0, 7, 10), (0, 4, 6)])
    result = context.pack_ranked(sources, [hits[i] for i in [0, 2, 1, 3]], 1024)
    block, = result.evidence
    assert block.text == "ABCDEFGHIJ" and block.match_ids == ["0", "2", "1", "3"]
    assert all(d.evidence_id == block.id for d in result.decisions)
    assert result.decisions[-1].decision == "overlap"
    assert not result.decisions[-1].attempts[0].added
    assert result.decisions[-1].attempts[0].trial_tokens == result.used_tokens


def test_neighbors_do_not_recurse_or_reach_beyond_document_edges(make_pool, toy_counter):
    sources, hits = make_pool(["first", "second", "third", "fourth"])
    for i, expected in [(0, "first\nsecond"), (1, "first\nsecond\nthird"), (3, "third\nfourth")]:
        result = context.pack_ranked(sources, [hits[i]], 1024, "neighbors")
        item, = result.evidence
        assert item.text == expected and item.match_ids == [str(i)]
        assert all(span.element_id != digest(i) for span in item.context_only)


def test_neighbor_lookup_stays_in_the_anchor_document(lexical_bundle):
    with indexing.open_index(lexical_bundle) as index:
        anchors = index.db.execute("SELECT passage_id, document_id FROM chunks WHERE ordinal=0").fetchall()
        assert len(anchors) > 1
        for key, doc in anchors:
            sources = evidence.Sources(index, [key], "neighbors")
            assert key in sources.children
            assert {sources.document(c.spans) for c in sources.children.values()} == {doc}


def test_native_blocks_are_isolated_and_lexical_only_disables_mmr(lexical_bundle, toy_counter):
    with indexing.open_index(lexical_bundle) as index:
        run = context.search_with_context(index, "training inference", expansion="parent")
        assert all(not e.context_only and len(e.spans) == 1 for e in run["context"].evidence)
        assert all(d.attempts[1].reason == "missing_parent" for d in run["context"].decisions if d.evidence_id)
        with pytest.raises(ValueError, match="vectors"):
            context.search_with_context(index, "training", mmr_lambda=.7)


def test_duplicate_id_and_mmr_keep_highest_ranked_text(make_pool, toy_counter):
    sources, hits = make_pool(["same", "other", "same"])
    repeated = context.pack_ranked(sources, [hits[0], dict(hits[0], rank=2)], 1024)
    assert repeated.supplied_ids == ["0"]
    assert repeated.decisions[1].decision == "duplicate" and repeated.decisions[1].evidence_id is None
    diverse = context.pack_ranked(sources, hits, 1024, order=["2", "1", "0"])
    assert diverse.supplied_ids == ["1", "0"]
    assert diverse.decisions[2].duplicate_of == "0"
    expanded = context.pack_ranked(sources, hits, 1024, "parent")
    assert expanded.evidence[0].text == "same\nother"
    assert expanded.decisions[0].attempts[1].reason == "duplicate"


def test_large_children_still_use_shared_evidence_budget(make_pool, toy_counter):
    sources, hits = make_pool(["first " * 700, "second " * 700])
    small, large = (context.pack_ranked(sources, hits, cap) for cap in (1024, 2048))
    assert small.supplied_ids == ["0"] and small.decisions[1].decision == "over_budget"
    assert large.supplied_ids == ["0", "1"]
    assert small.used_tokens <= 1024 < large.used_tokens <= 2048


def test_mmr_cross_encoder_scales_logits_and_penalizes_repeated_embeddings():
    matrix = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]], dtype=np.float32)
    hits = [dict(passage_id=key, score=score) for key, score in zip("abcd", (7., 6., 3., -3.))]

    def select(weight):
        return retrieval.mmr_order(matrix, matrix[2:3], hits, weight, relevance="cross_encoder", limit=2)

    assert select(1.) == ["a", "b"]
    assert select(.5) == ["a", "c"]
    for hit in hits:
        hit["score"] = 10 * hit["score"] - 100
    assert select(.5) == ["a", "c"]
    for hit in hits:
        hit["score"] = -1.
    assert select(.5) == ["a", "c"]
    assert select(1.) == ["a", "b"]
    assert retrieval.mmr_order(matrix[:0], None, [], .5, relevance="cross_encoder") == []
