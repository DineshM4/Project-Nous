import sqlite3
from contextlib import closing

import numpy as np
import pytest

from backend import retrieval
from backend.embeddings import QUERIES
from backend.indexing import Index, write_database
from ingestion.contracts import digest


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
    hits, contributions = retrieval._fuse(lexical, dense)
    assert contributions == {1: 1 / 61, 2: 1 / 62, 3: 1 / 63}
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
    assert retrieval.lexical_hits(index.db, '""*:!', 5, ["A"]) == []
    assert [k for k, _ in retrieval.lexical_hits(index.db, 'training") OR *', 5, ["A"])] == ["a1", "a2"]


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
                                     "--query", "inference time", "--document-id", "synthetic-alpha-v1",
                                     "--context-bytes", "13"])
    retrieval.main()
    report = json.loads(capsys.readouterr().out)
    assert report["bundle_id"] == meta["bundle_id"]
    assert report["request_id"] and report["generation"] == report["citation_validation"] == "not_run"
    assert report["context"]["serialized"] == '{"blocks":[]}'
    assert report["context"]["decisions"][0]["decision"] == "over_budget"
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


@pytest.fixture
def vector_index(tmp_path, monkeypatch):
    from backend import dense
    from backend.lexical_index import add_dense, build_lexical
    from ingestion.scifact import corpus_records

    docs, passages = corpus_records(
        b'{"_id":"a","title":"pebble","text":"alpha"}\n'
        b'{"_id":"b","title":"pebble","text":"beta"}\n'
        b'{"_id":"c","title":"sand","text":"gamma"}')
    for passage in passages:
        passage["passage_id"] = passage["document_id"]
    base = tmp_path / "lex"
    output = tmp_path / "vectors"
    build_lexical(base, {"dataset_id": "toy"}, docs, passages)
    calls = []

    def fake(texts, *, query):
        calls.append((query, texts))
        values = np.zeros((len(texts), dense.WIDTH), dtype=np.float32)
        for i, text in enumerate(texts):
            values[i, :2] = (1, 0) if query or "gamma" in text else (.6, .8)
        return values, 0

    monkeypatch.setattr(dense, "encode", fake)
    monkeypatch.setattr(dense, "available", lambda: True)
    monkeypatch.setattr(dense, "BATCH", 2)
    first = add_dense(base, output)
    assert add_dense(base, output) == first
    assert [len(batch) for _, batch in calls] == [2, 1]
    calls.clear()
    return base, output, calls


@pytest.mark.parametrize("fault", ["copy", "manifest", "matrix", "missing"])
def test_dense_build_rechecks_staged_files_before_publication(vector_index, tmp_path, monkeypatch, fault):
    import json
    from pathlib import Path

    from backend.lexical_index import add_dense, open_lexical

    base, _, _ = vector_index
    output = tmp_path / "new"
    write = Path.write_text

    def damage_after_hashing(path, text, **kwargs):
        if path.name == "bundle.json":
            matrix = path.parent / "documents.npy"
            if fault == "copy":
                (path.parent / "index.sqlite").write_bytes(b"truncated")
            elif fault == "manifest":
                meta = json.loads(text)
                del meta["bundle_id"]
                meta["dense"]["truncated_documents"] = 1
                meta["bundle_id"] = digest(meta)
                text = json.dumps(meta)
            elif fault == "matrix":
                matrix.write_bytes(b"corrupt")
            else:
                matrix.unlink()
        return write(path, text, **kwargs)

    monkeypatch.setattr(Path, "write_text", damage_after_hashing)
    with pytest.raises(ValueError, match="checksum|manifest changed|incomplete dense"):
        add_dense(base, output)
    assert not output.exists()
    with open_lexical(base) as source:
        assert source.dense is None


def test_exact_filtered_and_hybrid_search(vector_index):
    from backend.lexical_index import open_lexical

    base, output, calls = vector_index
    with open_lexical(base) as lexical, open_lexical(output) as index:
        assert not index.dense.vectors.flags.writeable
        assert retrieval.search(index, "pebble")["results"] == retrieval.search(lexical, "pebble")["results"]
        with pytest.raises(ValueError, match="unavailable"):
            retrieval.search(lexical, "pebble", mode="dense")
        assert not calls
        exact = retrieval.search(index, "pebble", mode="dense")
        assert [h["passage_id"] for h in exact["results"]] == ["c", "a", "b"]
        assert [h["score"] for h in exact["results"]] == pytest.approx([1, .6, .6])
        filtered = retrieval.search(index, "pebble", mode="hybrid", top_k=1, component_depth=1,
                                    document_ids=["b"], rrf_constant=3)
        assert filtered["results"][0]["passage_id"] == "b"
        assert filtered["results"][0]["score"] == .5
        assert all(branch[0]["contribution"] == .25 for branch in filtered["branches"].values())
        assert all(branch[0]["passage_id"] == "b" for branch in filtered["branches"].values())
        tied = retrieval.search(index, "pebble", mode="hybrid", top_k=1, component_depth=1)
        assert [b[0]["passage_id"] for b in tied["branches"].values()] == ["a", "c"]
        assert tied["results"][0]["passage_id"] == "a"
        assert tied["results"][0]["score"] == 1 / 61
        deep = retrieval.search(index, "pebble", mode="hybrid", top_k=1, component_depth=2)
        assert deep["results"][0]["score"] == 1 / 61 + 1 / 62
        assert len(deep["branches"]["dense"]) == 2
        for branch in deep["branches"].values():
            assert [hit["contribution"] for hit in branch] == [1 / 61, 1 / 62]
        assert calls == [(True, ["pebble"])] * 4
        only = retrieval.search(index, "absent", mode="hybrid")
        assert not only["branches"]["lexical"] and only["results"][0]["score"] == 1 / 61
        with pytest.raises(ValueError, match="incompatible dense backend"):
            retrieval.search(index, "pebble", mode="lexical", dense_backend="numpy")
        for options in ({"component_depth": True}, {"component_depth": 9}, {"component_depth": 101},
                        {"rrf_constant": 0}, {"rrf_constant": True}, {"dense_backend": "unsupported"}):
            with pytest.raises(ValueError):
                retrieval.search(index, "pebble", mode="hybrid", **options)


@pytest.mark.parametrize("fault", ["zero", "bad_norm", "nan", "revision", "text", "row_map", "checksum", "empty", "count"])
def test_invalid_dense_snapshot_never_reused(vector_index, fault):
    import json
    from backend.indexing import checksum
    from backend.lexical_index import add_dense, open_lexical

    base, output, calls = vector_index
    path = output / "documents.npy"
    metadata = output / "bundle.json"
    meta = json.loads(metadata.read_bytes())
    if fault == "empty":
        path.write_bytes(b"")
        meta["dense"]["matrix_sha256"] = checksum(path)
    elif fault == "count":
        meta["dense"]["truncated_documents"] = True
    elif fault == "revision":
        meta["dense"]["encoder"]["revision"] = "wrong"
    elif fault in ("text", "row_map"):
        meta["dense"]["records_sha256" if fault == "text" else "row_map_sha256"] = "0" * 64
    else:
        matrix = np.load(path, allow_pickle=False)
        matrix[0] *= {"zero": 0, "bad_norm": 2, "nan": np.nan, "checksum": -1}[fault]
        np.save(path, matrix, allow_pickle=False)
        if fault != "checksum":
            meta["dense"]["matrix_sha256"] = checksum(path)
    del meta["bundle_id"]
    meta["bundle_id"] = digest(meta)
    metadata.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        with open_lexical(output):
            pass
    with pytest.raises(ValueError):
        add_dense(base, output)
    assert not calls


def test_api_shares_vectors_and_rejects_stale_snapshot(vector_index, monkeypatch):
    from fastapi.testclient import TestClient
    from backend import dense
    from backend.search import create_app

    base, output, calls = vector_index
    with TestClient(create_app({"vector": output, "text": base})) as client:
        catalog = {b["alias"]: b["modes"] for b in client.get("/search/catalog").json()}
        assert catalog == {"vector": ["lexical", "dense", "hybrid"], "text": ["lexical"]}
        monkeypatch.setattr(dense, "read_matrix", lambda *_: pytest.fail("reopened matrix"))
        body = {"query": "pebble", "bundle_id": "vector"}
        assert client.post("/search", json=body).status_code == 200
        assert not calls
        for mode in ("dense", "hybrid"):
            result = client.post("/search", json={**body, "mode": mode}).json()
            assert result["encoder"] == dense.CONTRACT and result["config"]["dense_backend"] == "numpy"
            assert result["timings_ms"]["encoding"] >= 0
            assert result["context"]["decisions"][0]["passage_id"] == result["results"][0]["passage_id"]
            if mode == "hybrid":
                assert result["config"]["component_depth"] == 20
                assert result["branches"]["dense"][0]["contribution"] == 1 / 61
        assert len(calls) == 2
        for options in ({"component_depth": 1}, {"rrf_constant": 0}, {"dense_backend": "unsupported"}):
            assert client.post("/search", json={**body, "mode": "hybrid", **options}).status_code == 422
        unavailable = client.post("/search", json={**body, "mode": "dense", "dense_backend": "qdrant"})
        assert unavailable.status_code == 503 and unavailable.json()["error"]["code"] == "service_unavailable"
        assert client.post("/search", json={**body, "mode": "dense", "dense_backend": "numpy"}).status_code == 200
        (output / "documents.npy").write_bytes(b"changed")
        assert client.post("/search", json={**body, "mode": "dense"}).status_code == 503
        assert client.post("/search", json={**body, "bundle_id": "text"}).status_code == 200


def test_encoder_failure_keeps_lexical_available_and_logs_only_request_metadata(vector_index, monkeypatch, caplog):
    import logging
    from fastapi.testclient import TestClient
    from backend import dense, search

    _, output, _ = vector_index

    def fail(*args, **kwargs):
        raise dense.EncoderUnavailable("private model path")

    monkeypatch.setattr(dense, "encode", fail)
    caplog.set_level(logging.INFO, logger=search.__name__)
    with TestClient(search.create_app({"vector": output})) as client:
        body = {"query": "pebble private question", "bundle_id": "vector"}
        error = client.post("/search", json={**body, "mode": "hybrid"})
        assert error.status_code == 503 and "private model path" not in error.text
        result = client.post("/search", json=body)
        assert result.status_code == 200 and result.json()["results"]
        for response in (error, result):
            assert response.headers["X-Request-ID"] in caplog.text
        assert "elapsed_ms=" in caplog.text and body["query"] not in caplog.text


def test_missing_model_stops_benchmark_before_query_loop(vector_index, tmp_path, monkeypatch):
    import json
    from backend import dense
    from eval import ir

    _, output, calls = vector_index
    monkeypatch.setattr(dense, "available", lambda: False)
    config = json.loads((ir.ROOT / "experiments/scifact-hybrid.json").read_bytes())
    config["bundle"] = str(output)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    run = tmp_path / "benchmark"
    with pytest.raises(ValueError, match="local-model"):
        ir.run(path, run, compare=True)
    assert json.loads((run / "manifest.json").read_bytes())["status"] == "failed"
    assert not calls
