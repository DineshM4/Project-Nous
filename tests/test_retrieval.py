import numpy as np
import pytest

from backend import cli, retrieval
from backend.app import create_app
from ingestion.contracts import digest


def test_search_does_not_require_pdf_parser(lexical_bundle):
    import json
    import subprocess
    import sys

    # Import in a clean interpreter so the test runner cannot supply a cached parser.
    program = """
import sys
sys.modules["pymupdf"] = None
from backend.app import app
from backend.cli import main
main()
"""
    result = subprocess.check_output([sys.executable, "-c", program, "search", "--bundle", str(lexical_bundle),
                                      "--query", "inference time"])
    assert json.loads(result)["results"]


def test_fusion_union_overlap_and_exact_ties():
    lexical = [("z", 99), ("a", 45), ("l", 10)]
    dense = [("a", 0.9), ("z", 0.8), ("d", 0.7)]
    hits, contributions = retrieval._fuse(lexical, dense)
    assert contributions == {1: 1 / 61, 2: 1 / 62, 3: 1 / 63}
    assert [key for key, _ in hits] == ["a", "z", "d", "l"]
    assert [score for _, score in hits] == pytest.approx([1/61 + 1/62] * 2 + [1/63] * 2)


def test_arbitrary_lexical_search_and_stale_output(tmp_path):
    import hashlib
    from backend.indexing import build_lexical, open_index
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
    with open_index(target) as index:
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


def test_search_cli_returns_versioned_hits(lexical_bundle, monkeypatch, capsys):
    import json
    import socket

    def unexpected_connection(*args):
        pytest.fail("lexical search attempted to access the network")

    monkeypatch.setattr(socket.socket, "connect", unexpected_connection)
    meta = json.loads((lexical_bundle / "bundle.json").read_bytes())
    cli.main(["search", "--bundle", str(lexical_bundle), "--query", "inference time",
              "--document-id", "synthetic-alpha-v1", "--context-bytes", "13"])
    report = json.loads(capsys.readouterr().out)
    assert report["bundle_id"] == meta["bundle_id"]
    assert report["request_id"] and {"generation", "citation_validation"}.isdisjoint(report)
    assert report["context"]["serialized"] == '{"blocks":[]}'
    assert report["context"]["decisions"][0]["decision"] == "over_budget"
    first = report["results"][0]
    assert first["dataset_id"] == "nous-fixture"
    assert first["document_id"] == "synthetic-alpha-v1"
    assert first["rank"] == 1
    assert first["locator"]["kind"] == "pdf_page"


def test_search_preserves_accented_words_in_decomposed_queries(tmp_path):
    from backend.indexing import build_lexical, open_index
    from ingestion.scifact import corpus_records

    documents, passages = corpus_records(
        '{"_id":"1","title":"Naïve","text":"Example"}\n{"_id":"2","title":"Nai","text":"Example"}'.encode()
    )
    target = tmp_path / "lex"
    build_lexical(target, {"dataset_id": "test"}, documents, passages)
    with open_index(target) as index:
        hits = retrieval.search(index, "nai\u0308ve")["results"]
        assert hits == retrieval.search(index, "naïve")["results"]
        assert [hit["document_id"] for hit in hits] == ["1"]


@pytest.mark.parametrize("mode", retrieval.MODES)
def test_filter_precedes_branch_limits_and_keeps_negative_cosines(tmp_path, monkeypatch, mode):
    import hashlib
    from backend import dense
    from backend.indexing import add_dense, build_lexical, open_index

    # The unfiltered first place in both branches belongs to a different paper.
    examples = [("d", "other", "time time time", 1.), ("a", "focus", "time alpha", -.5),
                ("b", "focus", "time beta", .5), ("c", "focus", "clock", .8)]
    docs = {key: {"attribution": "toy", "license": "synthetic", "reuse": "tests"}
            for key in ("other", "focus", "empty")}
    passages = [{"passage_id": key, "document_id": paper, "text": text,
                 "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                 "locator": {"kind": "dataset_record", "record_id": paper}}
                for key, paper, text, _ in examples]
    target = tmp_path / "lexical"
    build_lexical(target, {"dataset_id": "toy"}, docs, passages)

    scores = {text: score for _, _, text, score in examples}

    def encode(texts, *, query, contract=None):
        vectors = np.zeros((len(texts), dense.MINILM["width"]), dtype=np.float32)
        vectors[:, 0] = 1 if query else [scores[text] for text in texts]
        vectors[:, 1] = np.sqrt(1 - vectors[:, 0] ** 2)
        return vectors, 0

    monkeypatch.setattr(dense, "encode", encode)
    add_dense(target, tmp_path / "dense")
    with open_index(tmp_path / "dense") as index:
        def run(paper, k):
            return retrieval.search(index, "time", document_ids=[paper], mode=mode, top_k=k,
                                    component_depth=k if mode == "hybrid" else None)

        unfiltered = retrieval.search(index, "time", mode=mode, top_k=1)
        assert all(branch[0]["passage_id"] == "d" for branch in unfiltered["branches"].values())
        assert run("empty", 1)["results"] == []
        result = run("focus", 1)
        for branch in result["branches"].values():
            assert len(branch) == 1 and branch[0]["passage_id"] != "d"
        hits = run("focus", 3)["results"]
        assert all(h["document_id"] == "focus" for h in hits)
        expected = {"lexical": ["a", "b"], "dense": ["c", "b", "a"], "hybrid": ["a", "b", "c"]}
        assert [h["passage_id"] for h in hits] == expected[mode]
        if mode == "dense":
            assert [h["score"] for h in hits] == pytest.approx([.8, .5, -.5])
        if mode == "hybrid":
            # Ranks (1, 3) narrowly beat (2, 2) despite their identical mean rank.
            assert [h["score"] for h in hits] == pytest.approx([1 / 61 + 1 / 63, 2 / 62, 1 / 61])


@pytest.fixture
def vector_index(tmp_path, monkeypatch):
    from backend import dense
    from backend.indexing import add_dense, build_lexical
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

    def fake(texts, *, query, contract=None):
        calls.append((query, texts))
        values = np.zeros((len(texts), dense.MINILM["width"]), dtype=np.float32)
        for i, text in enumerate(texts):
            values[i, :2] = (1, 0) if query or "gamma" in text else (.6, .8)
        return values, 0

    monkeypatch.setattr(dense, "encode", fake)
    monkeypatch.setattr(dense, "available", lambda *a: True)
    monkeypatch.setitem(dense.MINILM, "batch_size", 2)
    first = add_dense(base, output)
    assert add_dense(base, output) == first
    assert [len(batch) for _, batch in calls] == [2, 1]
    calls.clear()
    return base, output, calls


@pytest.mark.parametrize("fault", ["copy", "manifest", "matrix", "missing"])
def test_dense_build_rechecks_staged_files_before_publication(vector_index, tmp_path, monkeypatch, fault):
    import json
    from pathlib import Path

    from backend.indexing import add_dense, open_index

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
    with open_index(base) as source:
        assert source.dense is None


def test_exact_filtered_and_hybrid_search(vector_index):
    from backend.indexing import open_index

    base, output, calls = vector_index
    with open_index(base) as lexical, open_index(output) as index:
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
    from ingestion.contracts import checksum
    from backend.indexing import add_dense, open_index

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
        with open_index(output):
            pass
    with pytest.raises(ValueError):
        add_dense(base, output)
    assert not calls


def test_api_shares_vectors_and_rejects_stale_snapshot(vector_index, monkeypatch):
    from fastapi.testclient import TestClient
    from backend import dense

    base, output, calls = vector_index
    with TestClient(create_app({"vector": output, "text": base})) as client:
        catalog = {b["bundle_alias"]: b["modes"] for b in client.get("/search/catalog").json()}
        assert catalog == {"vector": ["lexical", "dense", "hybrid"], "text": ["lexical"]}
        monkeypatch.setattr(dense, "read_matrix", lambda *_: pytest.fail("reopened matrix"))
        body = {"query": "pebble", "bundle_alias": "vector"}
        assert client.post("/search", json=body).status_code == 200
        assert not calls
        for mode in ("dense", "hybrid"):
            result = client.post("/search", json={**body, "mode": mode}).json()
            assert result["encoder"] == dense.MINILM and result["config"]["dense_backend"] == "numpy"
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
        assert client.post("/search", json={**body, "bundle_alias": "text"}).status_code == 200


def test_encoder_failure_keeps_lexical_available_and_logs_only_request_metadata(vector_index, monkeypatch, caplog):
    import logging
    from fastapi.testclient import TestClient
    from backend import dense, search

    _, output, _ = vector_index

    def fail(*args, **kwargs):
        raise dense.EncoderUnavailable("private model path")

    monkeypatch.setattr(dense, "encode", fail)
    caplog.set_level(logging.INFO, logger=search.__name__)
    with TestClient(create_app({"vector": output})) as client:
        body = {"query": "pebble private question", "bundle_alias": "vector"}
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
    monkeypatch.setattr(dense, "available", lambda *a: False)
    config = json.loads((ir.ROOT / "experiments/scifact-hybrid.json").read_bytes())
    config["bundle"] = str(output)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    run = tmp_path / "benchmark"
    with pytest.raises(ValueError, match="local-model"):
        ir.run(path, run, compare=True)
    assert json.loads((run / "manifest.json").read_bytes())["status"] == "failed"
    assert not calls
