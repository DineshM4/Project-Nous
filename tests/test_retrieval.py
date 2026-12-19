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


def test_search_cli_returns_versioned_hits(toy_counter, lexical_bundle, monkeypatch, capsys):
    import json
    import socket

    def unexpected_connection(*args):
        pytest.fail("lexical search attempted to access the network")

    monkeypatch.setattr(socket.socket, "connect", unexpected_connection)
    meta = json.loads((lexical_bundle / "bundle.json").read_bytes())
    cli.main(["search", "--bundle", str(lexical_bundle), "--query", "inference time",
              "--document-id", "synthetic-alpha-v1", "--context-tokens", "13"])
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
        assert deep["results"][0]["score"] == 123 / (61 * 62)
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


def test_rrf_equal_fractions_break_ties_by_passage_id():
    # At depth 39 both pairs score exactly 5/198. Adding rounded reciprocals favors z.
    def branch(prefix, positions):
        return [(positions.get(i, f"{prefix}{i}"), 1 / i) for i in range(1, 40)]

    hits, weights = retrieval._fuse(branch("l", {6: "z", 12: "a"}), branch("d", {39: "z", 28: "a"}))
    assert hits[:2] == [("a", 5 / 198), ("z", 5 / 198)]
    assert weights[6] == 1 / 66 and weights[39] == 1 / 99

    # A genuine lead of less than 2e-9 must still beat ID order.
    near, _ = retrieval._fuse(branch("l", {1: "z", 2: "a"}), branch("d", {3: "z", 2: "a"}), constant=1000)
    assert [key for key, _ in near[:2]] == ["z", "a"]
    assert 0 < near[0][1] - near[1][1] < 2e-9


@pytest.mark.parametrize("model", ["minilm", "bge-m3"])
def test_filtered_rank_change_and_final_hydration(tmp_path, monkeypatch, model):
    from hashlib import sha256
    from unittest.mock import Mock

    from backend import dense, indexing

    # Six equal-length children. x wins both branches before filtering, and e
    # should stay outside both depth-3 lists. Each document has its own passage IDs.
    examples = [
        ("x", "outside", "café café café café", 1.0),
        ("d", "right", "café tea milk water", -1.0),
        ("b", "right", "café café milk water", 0.8),
        ("a", "left", "café café café water", -0.5),
        ("c", "left", "tea soda milk water", 0.6),
        ("e", "right", "tea tea soda water", -0.8),
    ]
    docs = {key: dict(attribution=key, license="synthetic", reuse="test") for key in ("left", "right", "outside")}
    passages = [dict(passage_id=key, document_id=doc, text=text, content_sha256=sha256(text.encode()).hexdigest(),
                     locator=dict(kind="dataset_record", record_id=doc)) for key, doc, text, _ in examples]
    scores = {text: score for _, _, text, score in examples}
    calls = []

    def encode(texts, *, query, contract):
        assert contract == dense.PROFILES[model]
        if query:
            calls.append(texts)
        rows = np.zeros((len(texts), contract["width"]), dtype=np.float32)
        rows[:, 0] = 1 if query else [scores[t] for t in texts]
        rows[:, 1] = np.sqrt(1 - rows[:, 0] ** 2)
        return rows, 0

    monkeypatch.setattr(dense, "encode", encode)
    indexing.build_lexical(tmp_path / "lex", {"dataset_id": "toy"}, docs, passages)
    indexing.add_dense(tmp_path / "lex", tmp_path / "dense", model)
    query = '"cafe\u0301" + *?!'
    with indexing.open_index(tmp_path / "dense") as index:
        unfiltered = retrieval.search(index, query, top_k=1, mode="hybrid", component_depth=1)
        assert all(branch[0]["passage_id"] == "x" for branch in unfiltered["branches"].values())
        calls.clear()
        fetch = Mock(wraps=retrieval._fetch_passages)
        monkeypatch.setattr(retrieval, "_fetch_passages", fetch)
        result = retrieval.search(index, query, top_k=2, mode="hybrid", component_depth=3,
                                  document_ids=["right", "left", "right"])
        assert calls == [[query]] and result["document_ids"] == ["left", "right"]
        lexical, cosine = (result["branches"][branch] for branch in ("lexical", "dense"))
        assert [h["passage_id"] for h in lexical] == ["a", "b", "d"]
        # FTS5 floors IDF at 1e-6 for this common term. Every length equals the average.
        assert [h["score"] for h in lexical] == pytest.approx([1e-6 * 2.2 * n / (1.2 + n) for n in (3, 2, 1)])
        assert [h["passage_id"] for h in cosine] == ["b", "c", "a"]
        assert [h["score"] for h in cosine] == pytest.approx([0.8, 0.6, -0.5])
        for branch in (lexical, cosine):
            assert [h["rank"] for h in branch] == [1, 2, 3]
            assert [h["contribution"] for h in branch] == [1/61, 1/62, 1/63]
        # b (2, 1) passes a (1, 3). The single-branch candidates stay in the trace.
        expected = [("b", 1/62 + 1/61), ("a", 1/61 + 1/63)]
        fetch.assert_called_once()
        assert [key for key, _ in fetch.call_args.args[1]] == ["b", "a"]
        assert [h["passage_id"] for h in result["results"]] == ["b", "a"]
        for rank, (hit, (key, score)) in enumerate(zip(result["results"], expected, strict=True), 1):
            source = next(p for p in passages if p["passage_id"] == key)
            assert hit == {**source, **docs[source["document_id"]], "rank": rank,
                           "dataset_id": "toy", "score": pytest.approx(score, abs=1e-16)}


def test_dense_one_float32_step_beats_id_order():
    from backend.dense import DenseRows

    higher = np.nextafter(np.float32(0.5), np.float32(1))
    values = np.array([0.5, higher, 0.5, -1], dtype=np.float32)
    rows = np.stack([values, np.sqrt(1 - values ** 2)], axis=1)
    ids = ("a", "z", "b", "x")
    dense = DenseRows(rows, ids, {key: i for i, key in enumerate(ids)}, ("paper",) * len(ids))
    assert dense.nearest(np.array([[1, 0]], dtype=np.float32), 4, reversed(ids)) == [
        ("z", float(higher)), ("a", 0.5), ("b", 0.5), ("x", -1.0)]


@pytest.mark.parametrize(("mode", "stages"), [
    ("lexical", {"lexical": 1, "fetch": 16}),
    ("dense", {"encoding": 2, "dense": 4, "fetch": 16}),
    ("hybrid", {"lexical": 1, "encoding": 2, "dense": 4, "fusion": 8, "fetch": 16}),
])
def test_search_stage_trace_isolated_from_packing(vector_index, monkeypatch, mode, stages):
    from backend import context, dense, indexing

    # Advance only inside real stage calls. No wall-clock thresholds or sleeps.
    elapsed = 0

    def timed(module, name, ms):
        operation = getattr(module, name)

        def run(*args, **kwargs):
            nonlocal elapsed
            elapsed += ms
            return operation(*args, **kwargs)

        monkeypatch.setattr(module, name, run)

    for module in (retrieval, context):
        monkeypatch.setattr(module, "perf_counter", lambda: elapsed / 1000)
    timed(retrieval, "lexical_hits", 1)
    timed(dense, "encode", 2)
    timed(retrieval, "_dense_hits", 4)
    timed(retrieval, "_fuse", 8)
    timed(retrieval, "_fetch_passages", 16)
    timed(context, "pack_ranked", 32)
    _, output, calls = vector_index
    with indexing.open_index(output) as index:
        result = context.search_with_context(index, "pebble", mode=mode, context_tokens=13)
    assert result["timings_ms"] == pytest.approx(stages)
    assert result["retrieval_ms"] == pytest.approx(sum(stages.values()))
    assert result["packing_ms"] == pytest.approx(32)
    assert calls == ([] if mode == "lexical" else [(True, ["pebble"])])
    assert result["results"] and not result["context"].supplied_ids


def test_split_record_hydrates_child_range_and_original_fields(tmp_path):
    from hashlib import sha256

    from tokenizers import Tokenizer, models, pre_tokenizers

    from backend import indexing, snapshot
    from backend.token_windows import TokenBudget
    from ingestion.scifact import corpus_records

    docs, passages = corpus_records('{"_id":"0042","title":"Café ☕","text":"first pair last pair"}'.encode())
    original, = passages
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    rows = snapshot.native(docs, passages, TokenBudget(tokenizer, 2))
    indexing.build_rows(tmp_path / "split", {"dataset_id": "toy"}, rows, digest([docs, passages]))
    with indexing.open_index(tmp_path / "split") as index:
        hit, = retrieval.search(index, "last", document_ids=["0042"])["results"]
    assert hit["passage_id"] != original["passage_id"]
    assert hit["text"] == "last pair" == original["text"][18:27]
    assert hit["content_sha256"] == sha256(b"last pair").hexdigest()
    assert hit["locator"] == {**original["locator"], "element_id": original["passage_id"], "element_range": [18, 27]}


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_rerank_after_filtered_retrieval_and_before_packing(toy_counter, vector_index, monkeypatch, mode):
    from unittest.mock import Mock

    from backend import indexing, reranker
    from backend.context import search_with_context

    _, path, calls = vector_index
    score = Mock(return_value=[-2., 0.])
    monkeypatch.setattr(reranker, "score", score)
    with indexing.open_index(path) as index:
        if mode == "hybrid":
            with pytest.raises(ValueError, match="between 20 and 100"):
                retrieval.search(index, "pebble", mode=mode, rerank=True, top_k=1, component_depth=19)
        with pytest.raises(ValueError, match="boolean"):
            retrieval.search(index, "pebble", mode=mode, rerank=1)
        run = search_with_context(index, "pebble", mode=mode, document_ids=["a", "b"], top_k=1,
                                  rerank=True, context_tokens=3200)
    assert calls == [(True, ["pebble"])]
    score.assert_called_once_with("pebble", ["pebble\nalpha", "pebble\nbeta"])
    assert run["context"].supplied_ids == ["b"]
    assert run["results"][0]["score"] == 0
    assert run["reranker"]["movements"][0]["retrieval_score"] == pytest.approx(2 / 62 if mode == "hybrid" else .6)
    assert all([h["passage_id"] for h in branch] == ["a", "b"] for branch in run["branches"].values())
    assert sum(run["timings_ms"].values()) <= run["retrieval_ms"]


def test_mmr_reuses_one_encoding_and_only_reorders_final_candidates(toy_counter, vector_index):
    from backend import indexing, context

    _, path, calls = vector_index
    with indexing.open_index(path) as index:
        original = context.search_with_context(index, "pebble", top_k=3, mode="hybrid")
        calls.clear()
        run = context.search_with_context(index, "pebble", top_k=3, mode="hybrid", mmr_lambda=1.)
        assert run["results"] == original["results"] and run["branches"] == original["branches"]
        assert run["context"].supplied_ids == run["mmr"] == ["c", "a", "b"]
        assert calls == [(True, ["pebble"])] and run["timings_ms"]["mmr"] >= 0


def test_native_and_shared_scifact_windows(tmp_path, monkeypatch, toy_counter):
    import json
    from backend import dense, indexing, token_windows
    from ingestion import scifact
    from ingestion.contracts import checksum

    docs, passages = scifact.corpus_records(json.dumps(
        {"_id": "1", "title": "Café", "text": "word " * 700 + "end"}).encode())
    source = dict(dataset_id=scifact.DATASET, archive_sha256=scifact.ARCHIVE_SHA256)
    lexical = tmp_path / "lexical"
    indexing.build_lexical(lexical, source, docs, passages)
    monkeypatch.setattr(token_windows, "minilm_tokenizer", lambda: toy_counter)
    monkeypatch.setattr(token_windows, "bge_tokenizer", lambda: toy_counter)
    monkeypatch.setattr(dense, "encode", lambda texts, *, query, contract:
                        (np.eye(len(texts), contract["width"], dtype=np.float32), 0))
    baseline = indexing.add_dense(lexical, tmp_path / "mini")
    control = indexing.add_dense(lexical, tmp_path / "shared", "bge-m3", window_profile="minilm")
    assert baseline["chunks_sha256"] == control["chunks_sha256"]
    assert control["dense"]["native_windows"]["limit"] == 224
    manifest = tmp_path / "shared/bundle.json"
    original = checksum(manifest)
    with pytest.raises(ValueError, match="different window"):
        indexing.add_dense(lexical, tmp_path / "shared", "bge-m3")
    assert checksum(manifest) == original
    native = indexing.add_dense(lexical, tmp_path / "native", "bge-m3")
    assert native["dense"]["native_windows"]["limit"] == 512
    with indexing.open_index(tmp_path / "native") as index:
        assert index.dense.vectors.shape == (2, 1024)
        assert "".join(row[0] for row in index.db.execute("SELECT text FROM chunks ORDER BY ordinal")) == passages[0]["text"]
