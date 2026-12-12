import sqlite3
from contextlib import closing

import numpy as np
import pytest

from backend import retrieval
from backend.embeddings import QUERIES
from backend.indexing import Index, write_database


@pytest.fixture
def index(tmp_path):
    # Strong distractors from paper B fill even the hybrid component depth.
    examples = [(f"b{i:02}", "B", QUERIES["retrieval_timing"], 1.0) for i in range(12)]
    examples += [
        ("a2", "A", "training methodology", 0.5),
        ("a1", "A", "training methodology", -0.5),
        ("a3", "A", "clock", 0.8),
        ("a4", "A", "clock", 0.2),
        ("c1", "C", "clock", -1.0),
    ]
    records = [{"block_id": key, "paper_version_id": paper, "text": text,
                "locator": {"kind": "pdf_page", "value": 1}}
               for key, paper, text, _ in examples]
    papers = [{"paper_version_id": key} for key in ("A", "B", "C", "empty")]
    path = tmp_path / "fixture.sqlite"
    write_database(path, papers, records, {"manifest_sha256": "fixture", "blocks_sha256": "fixture"})
    values = np.array([cosine for *_, cosine in examples], dtype=np.float32)
    documents = np.column_stack((values, np.sqrt(1 - values**2)))
    queries = {key: np.array([1, 0], dtype=np.float32) for key in QUERIES}
    with closing(sqlite3.connect(path)) as db:
        yield Index(db, documents, queries, tuple(r["block_id"] for r in records), {})


@pytest.mark.parametrize(("mode", "expected"), [
    ("lexical", ["a1", "a2"]), ("dense", ["a3", "a2", "a4", "a1"]), ("hybrid", ["a2", "a1", "a3", "a4"]),
])
def test_filter_before_truncation_and_exact_rank(index, mode, expected):
    trace = retrieval.inspect(index, "A", "retrieval_timing", mode, 5)
    hits = trace["candidates"]
    assert [hit["block_id"] for hit in hits] == expected
    assert [hit["rank"] for hit in hits] == list(range(1, len(hits) + 1))
    assert all(hit["evidence"]["paper_version_id"] == "A" for hit in hits)
    assert trace["mode"] == mode
    assert trace["dimension_id"] == "retrieval_timing"
    assert retrieval.retrieve(index, "A", "retrieval_timing", mode, 1)[0].block_id == expected[0]
    if mode == "hybrid":
        assert (hits[0]["lexical_rank"], hits[0]["dense_rank"]) == (2, 2)
        assert hits[0]["score"] == pytest.approx(2 / 62)
        assert hits[2]["score"] == pytest.approx(1 / 61)
    if mode == "dense":
        assert [hit["score"] for hit in hits] == pytest.approx([0.8, 0.5, 0.2, -0.5])


def test_fusion_union_overlap_and_exact_ties():
    lexical = [("z", 99), ("a", 45), ("l", 10)]
    dense = [("a", 0.9), ("z", 0.8), ("d", 0.7)]
    hits = retrieval._fuse(lexical, dense)
    assert [h.block_id for h in hits] == ["a", "z", "d", "l"]
    assert [h.score for h in hits] == pytest.approx([1/61 + 1/62] * 2 + [1/63] * 2)


@pytest.mark.parametrize("mode", retrieval.MODES)
def test_empty_and_stable_top_five(index, mode):
    assert retrieval.inspect(index, "empty", "retrieval_timing", mode, 5)["candidates"] == []
    hits = retrieval.retrieve(index, "B", "retrieval_timing", mode)
    assert [hit.block_id for hit in hits] == [f"b{i:02}" for i in range(5)]


def test_dense_only_candidates_and_literal_fts_input(index):
    assert not retrieval.retrieve(index, "C", "retrieval_timing", "lexical")
    hit, = retrieval.retrieve(index, "C", "retrieval_timing", "hybrid")
    assert hit.lexical_rank is None and hit.dense_rank == 1
    assert retrieval._lexical(index, "A", '""*:!', 5) == []
    assert [k for k, _ in retrieval._lexical(index, "A", 'training") OR *', 5)] == ["a1", "a2"]


@pytest.mark.parametrize(("paper", "dimension", "mode", "k"), [
    ("A' OR 1=1 --", "retrieval_timing", "dense", 5),
    ("A", "custom", "lexical", 5), ("A", "retrieval_timing", "invalid", 5),
    ("A", "retrieval_timing", "dense", 0), ("A", "retrieval_timing", "dense", 6),
])
def test_invalid_requests(index, paper, dimension, mode, k):
    with pytest.raises(ValueError):
        retrieval.retrieve(index, paper, dimension, mode, k)


def test_hybrid_component_depth_is_applied_before_fusion(index):
    # Lexical ties sort by ascending ID. Reverse the dense order so its ten
    # candidates overlap only the last eight of the lexical top ten.
    for i in range(12):
        index.documents[i] = (i / 12, np.sqrt(1 - (i / 12)**2))
    best = retrieval.retrieve(index, "B", "retrieval_timing", "hybrid")
    assert all(2 <= int(hit.block_id[1:]) <= 9 for hit in best)
    assert (best[0].lexical_rank, best[0].dense_rank) == (3, 10)
    assert best[0].block_id == "b02"


def test_inspect_cli_is_repeatable_and_offline(tmp_path, monkeypatch, capsys):
    import json
    import socket
    import sys

    from backend import indexing
    from ingestion.cli import build_bundle

    def unexpected_call(*args, **kwargs):
        pytest.fail("inspection attempted to embed or access the network")

    source = tmp_path / "source"
    bundle = tmp_path / "index"
    build_bundle(indexing.ROOT / "tests/fixtures/corpus/manifest.json", source, root=indexing.ROOT)
    indexing.build_index(source / "blocks.jsonl", bundle, "fixture")
    paper = json.loads((source / "manifest.json").read_text())["papers"][0]["paper_version_id"]
    monkeypatch.setattr(socket.socket, "connect", unexpected_call)
    monkeypatch.setattr(indexing, "offline_encoder", unexpected_call)
    for mode in retrieval.MODES:
        monkeypatch.setattr(sys, "argv", ["retrieval", "inspect", "--bundle", str(bundle),
                                         "--paper-id", paper, "--dimension", "retrieval_timing",
                                         "--mode", mode, "--top-k", "5"])
        retrieval.main()
        first = capsys.readouterr().out
        retrieval.main()
        assert capsys.readouterr().out == first
        hits = json.loads(first)["candidates"]
        assert len(hits) == 5
        assert all(hit["evidence"]["paper_version_id"] == paper for hit in hits)


def test_arbitrary_lexical_search_and_stale_output(tmp_path):
    import hashlib
    from backend.lexical_index import build_lexical, open_lexical
    from backend.retrieval import search

    passages = []
    documents = {}
    for key, text in [("a", "pebble pebble pebble"), ("b", "pebble sand"), ("c", "pebble sand")]:
        documents[key] = {"attribution": "Test fixture", "license": "synthetic", "reuse": "tests only"}
        passages.append({"passage_id": key, "document_id": key, "text": text,
                         "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                         "locator": {"kind": "dataset_record", "record_id": key}})
    target = tmp_path / "lex"
    source = {"dataset_id": "unit-fixture"}
    meta = build_lexical(target, source, documents, passages)
    assert build_lexical(tmp_path / "again", source, documents, reversed(passages)) == meta
    with pytest.raises(ValueError, match="different corpus"):
        build_lexical(target, {"dataset_id": "other"}, documents, passages)
    with open_lexical(target) as index:
        all_hits = search(index, "  pebble  ")["results"]
        assert [hit["document_id"] for hit in all_hits] == ["a", "b", "c"]
        assert [hit["rank"] for hit in all_hits] == [1, 2, 3]
        filtered = search(index, "pebble", top_k=1, document_ids=["c", "b"])["results"]
        assert [h["document_id"] for h in filtered] == ["b"]
        assert filtered[0]["score"] == all_hits[1]["score"]
        assert search(index, 'pebble") OR *')["results"] == all_hits
        assert not search(index, "water")["results"]
        assert not search(index, '"*?!')["results"]
        for options in [dict(query="  "), dict(query="x"*1025), dict(query="sand", top_k=0),
                        dict(query="sand", document_ids=[]), dict(query="sand", document_ids=["absent"])]:
            with pytest.raises(ValueError):
                search(index, **options)


def test_search_cli_returns_versioned_hits(comparison_index_dir, tmp_path, monkeypatch, capsys):
    import json
    import sys
    from backend import retrieval
    from backend.indexing import ROOT
    from backend.lexical_index import build_pdf_lexical

    target = tmp_path / "lexical"
    manifest = ROOT / "tests/fixtures/comparisons/sources/manifest.json"
    meta = build_pdf_lexical(comparison_index_dir.parent / "corpus", target, fixture_manifest=manifest)
    monkeypatch.setattr(sys, "argv", ["retrieval", "search", "--bundle", str(target),
                                     "--query", "inference time", "--document-id", "synthetic-alpha-v1"])
    retrieval.main()
    report = json.loads(capsys.readouterr().out)
    assert report["bundle_id"] == meta["bundle_id"]
    first = report["results"][0]
    assert first["dataset_id"] == "nous-fixture"
    assert first["document_id"] == "synthetic-alpha-v1"
    assert first["rank"] == 1
    assert first["locator"]["kind"] == "pdf_page"


def test_search_preserves_accented_words_in_decomposed_queries(tmp_path):
    from backend.lexical_index import build_lexical, open_lexical
    from ingestion.scifact import corpus_records

    documents, passages = corpus_records(
        '{"_id":"1","title":"Naïve","text":"Example"}\n{"_id":"2","title":"Nai","text":"Example"}'.encode()
    )
    target = tmp_path / "lex"
    build_lexical(target, {"dataset_id": "test"}, documents, passages)
    with open_lexical(target) as index:
        hits = retrieval.search(index, "nai\u0308ve")["results"]
        assert hits == retrieval.search(index, "naïve")["results"]
        assert [hit["document_id"] for hit in hits] == ["1"]


def test_pdf_lexical_rankings_match_v1(comparison_index, comparison_index_dir, tmp_path):
    from backend.indexing import ROOT
    from backend.lexical_index import build_pdf_lexical, open_lexical

    manifest = ROOT / "tests/fixtures/comparisons/sources/manifest.json"
    target = tmp_path / "lexical"
    build_pdf_lexical(comparison_index_dir.parent / "corpus", target, fixture_manifest=manifest)
    with open_lexical(target) as index:
        for (paper,) in comparison_index.db.execute("SELECT paper_version_id FROM papers"):
            for dimension, text in QUERIES.items():
                expected = retrieval.retrieve(comparison_index, paper, dimension, "lexical")
                hits = retrieval.search(index, text, top_k=5, document_ids=[paper])["results"]
                assert [(h["passage_id"], h["score"]) for h in hits] == [(h.block_id, h.score) for h in expected]
