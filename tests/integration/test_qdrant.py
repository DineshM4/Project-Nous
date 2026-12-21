"""The opt-in test creates and removes its own uniquely named local collection."""

import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend import qdrant_index as db
from backend.app import create_app
from backend.indexing import open_index
from eval import qdrant_benchmark as benchmark


def test_boundary_and_short_filter():
    ref = [("a", 1.), ("b", .9), ("c", .9 - db.TOL / 2)]
    result = benchmark.fidelity(ref, [ref[0], ref[2]], 2, exact=True)
    assert result == {"overlap": .5, "adjusted": 1., "ambiguous": True}
    assert benchmark.fidelity(ref, ref[:2], 10)["overlap"] == pytest.approx(2 / 3)
    assert benchmark.checked_sample(ref, ref[:2], 10, exact=False)["underfilled"]
    assert not benchmark.checked_sample(ref, ref, 10, exact=False)["underfilled"]
    assert benchmark.fidelity([], [], 10) is None
    for invalid in ([ref[0]], ref[1:], [ref[0], ref[0]], [ref[0], ("b", .89)]):
        with pytest.raises(ValueError):
            benchmark.fidelity(ref, invalid, 2, exact=True)


@pytest.mark.parametrize("fault", [
    "duplicate", "negative", "outside", "boolean", "payload", "filter", "nan", "score", "missing", "too_many",
])
def test_reject_bad_hits_without_a_server(fault):
    import numpy as np

    rows = SimpleNamespace(ids=("a", "b"), document_ids=("p", "q"), vectors=np.eye(2))
    index = SimpleNamespace(dense=rows, manifest={"bundle_id": "test", "source": {"dataset_id": "toy"}})
    point = SimpleNamespace(id=0, payload=db.payload(index, 0), score=1.)
    vector = rows.vectors[:1]
    assert db._checked_hits(index, [point], vector, 1, ["p"]) == [("a", 1.)]
    if fault in ("negative", "outside", "boolean"):
        point.id = {"negative": -1, "outside": 2, "boolean": False}[fault]
    elif fault == "payload":
        point.payload["passage_id"] = "b"
    elif fault in ("nan", "score", "missing"):
        point.score = {"nan": float("nan"), "score": .95, "missing": None}[fault]
    with pytest.raises(db.Unavailable):
        db._checked_hits(index, [point, point] if fault == "duplicate" else [point], vector,
                         0 if fault == "too_many" else 2, ["q"] if fault == "filter" else ["p"])


@pytest.mark.skipif(os.getenv("NOUS_QDRANT_TEST") != "1", reason="requires local Qdrant and SciFact dense bundle")
@pytest.mark.optional
def test_projection(monkeypatch):
    from qdrant_client import models

    monkeypatch.setattr(db, "CONFIG", {**db.CONFIG, "test": uuid4().hex})
    bundle = Path("work/scifact-dense")
    with open_index(bundle) as index:
        rows, service = index.dense, db.client()
        name = db.collection(index.manifest)
        request = {"bundle_alias": "s", "mode": "dense", "dense_backend": "qdrant", "query": "memory loss"}
        assert not service.collection_exists(name)
        upsert = service.upsert

        def interrupt(*args, **kwargs):
            assert upsert(*args, **kwargs).status == "completed"
            raise KeyboardInterrupt

        def assert_disabled():
            with TestClient(create_app({"s": bundle})) as api:
                assert api.get("/search/catalog").json()[0]["dense_backends"] == ["numpy"]
                assert api.post("/search", json=request).status_code == 503
                assert api.post("/search", json={**request, "dense_backend": "numpy"}).status_code == 200

        try:
            with monkeypatch.context() as patch:
                patch.setattr(service, "upsert", interrupt)
                with pytest.raises(KeyboardInterrupt):
                    db.build(index)
            assert service.count(name).count == 128
            assert_disabled()
            report = db.build(index, rebuild=True)
            assert report["indexed"] == len(rows.ids)
            assert db.build(index) == report

            # Once startup verification passes, only query_points may touch the server.
            with TestClient(create_app({"s": bundle})) as api, monkeypatch.context() as patch:
                calls = []

                def search(*args, **kwargs):
                    calls.append(args[0])
                    return service.query_points(*args, **kwargs)

                stub = SimpleNamespace(query_points=search)
                patch.setattr(db, "client", lambda: stub)
                assert api.get("/search/catalog").json()[0]["dense_backends"] == list(db.BACKENDS)
                assert not calls
                for docs in (None, list(rows.document_ids[1:6])):
                    response = api.post("/search", json={**request, "mode": "hybrid", "document_ids": docs})
                    assert response.status_code == 200
                    result = response.json()
                    assert result["qdrant"] == {"collection": name, "exact": False, "ef": db.SEARCH_EF}
                    assert all(hit["document_id"] in (docs or rows.document_ids) for hit in result["results"])
                assert calls == [name, name]

                def down(*args, **kwargs):
                    raise ConnectionError("offline")

                stub.query_points = down
                assert api.post("/search", json=request).status_code == 503
                assert api.post("/search", json={**request, "dense_backend": "numpy"}).status_code == 200
                assert api.post("/search", json={"bundle_alias": "s", "query": "memory"}).status_code == 200
                stub.query_points = lambda *a, **kw: SimpleNamespace(points=[])
                assert api.post("/search", json=request).status_code == 503
                stub.query_points = search
                assert api.post("/search", json={**request, "dense_backend": "qdrant-exact"}).status_code == 200

            selected = list(dict.fromkeys(rows.document_ids))[:80]
            for docs in (None, selected):
                eligible = None if docs is None else [key for key, doc in zip(rows.ids, rows.document_ids, strict=True)
                                                       if doc in docs]
                ref = rows.nearest(rows.vectors[:1], len(rows.ids), eligible)
                hits = db.query(index, rows.vectors[:1], 10, docs)
                assert benchmark.fidelity(ref, hits, 10, exact=True)["adjusted"] == 1
            assert len(selected) < len(eligible) < db.SCAN_ROWS
            _, before = benchmark.telemetry(name)
            db.query(index, rows.vectors[:1], 10, ef=db.SEARCH_EF)
            hits = db.query(index, rows.vectors[:1], 10, selected, ef=db.SEARCH_EF)
            assert benchmark.fidelity(ref, hits, 10)["overlap"] == 1
            _, after = benchmark.telemetry(name)
            for path in ("unfiltered_hnsw", "filtered_small_cardinality"):
                assert after[path] > before.get(path, 0)

            # Corruption outside the first scroll batch must disable a same-sized projection.
            last = len(rows.ids) - 1
            service.set_payload(name, payload={"passage_id": "wrong"}, points=[last], wait=True)
            assert_disabled()
            service.upsert(name, points=[models.PointStruct(id=last, vector=rows.vectors[0].tolist(),
                                                            payload=db.payload(index, last))], wait=True)
            with pytest.raises(db.Unavailable, match="vector mismatch"):
                db.verify(index)
            assert index.qdrant_collection is None
            db.build(index, rebuild=True)
            service.update_collection(name, metadata={"bundle_id": "unrelated"})
            with pytest.raises(ValueError, match="unrelated"):
                db.build(index, rebuild=True)
            assert service.count(name).count == len(rows.ids)
            assert_disabled()
        finally:
            if service.collection_exists(name):
                service.delete_collection(name)


@pytest.mark.parametrize("hits", [
    [("b", 1.), ("a", .9)],
    [("a", float("nan")), ("b", .9)],
])
def test_exact_parity_requires_finite_scores_for_the_correct_ids(hits):
    with pytest.raises(ValueError, match="exact parity"):
        benchmark.fidelity([("a", 1.), ("b", .9)], hits, 2, exact=True)


def test_empty_filter_never_becomes_global_search():
    with pytest.raises(ValueError, match="empty"):
        db.query(None, None, 10, [])


def test_filtered_parity_failure_prevents_any_approximate_search(monkeypatch, tmp_path):
    config = benchmark.Config.model_validate_json(Path("experiments/scifact-hybrid.json").read_bytes())
    queries = {qid: qid for qid in config.query_ids}
    monkeypatch.setattr(benchmark, "validate_inputs", lambda *_: (queries, None, None))
    monkeypatch.setattr(benchmark, "version", lambda _: "test")
    monkeypatch.setattr(benchmark.dense, "encode", lambda texts, **kw: (texts[0], 0))
    monkeypatch.setattr(db, "verify", lambda _: {})
    monkeypatch.setattr(benchmark, "telemetry", lambda _: (0, {}))
    calls = []
    hits = [("a", .8), ("b", .7), ("c", .6)]

    def query(index, vector, k, documents, *, ef=None):
        assert ef is None
        calls.append((vector, documents))
        return hits if documents is None else hits[:1]

    monkeypatch.setattr(db, "query", query)
    rows = SimpleNamespace(ids=("a", "b", "c"), document_ids=("p", "q", "p"),
                           nearest=lambda v, k, allowed: hits if allowed is None else hits[::2])
    index = SimpleNamespace(dense=rows, qdrant_collection="test",
                            manifest={"dense": {"encoder": {}}, "source": {}, "chunks_sha256": "test"})
    with pytest.raises(ValueError, match="exact parity"):
        benchmark.compare(index, config, {"first_documents": 1, "search_ef": [16, 64]}, tmp_path)
    assert calls == [(q, None) for q in queries] + [(config.query_ids[0], ["p"])]
    assert not list(tmp_path.iterdir())


def test_measurement_boundaries_and_rotation(monkeypatch):
    clock, calls, reads = 0, [], []
    hits = [("a", 1.)]

    def telemetry(name):
        nonlocal clock
        clock += 5
        reads.append(len(calls))
        return 1, {"unfiltered_exact": len(calls) // 2}

    def request(key, qid):
        nonlocal clock
        calls.append(key)
        clock += 2 if len(calls) <= 20 else 1
        return hits

    def check(key, qid, result):
        nonlocal clock
        clock += 3
        return {**benchmark.checked_sample(hits, result, 1, exact=True),
                "encoding": 10, "dense": 15, "fetch": 10, "retrieval": 40, "packing": 5}

    monkeypatch.setattr(benchmark, "perf_counter", lambda: clock)
    monkeypatch.setattr(benchmark, "telemetry", telemetry)
    report, samples = benchmark.measure(list(range(11)), ["numpy", "exact"], request, check, "test")
    assert reads == [20, 86] and calls[20:24] == ["exact", "numpy", "numpy", "exact"]
    assert report["counter_deltas"] == {"unfiltered_exact": 33}
    for key, stats in report["variants"].items():
        assert [r["pass"] for r in samples[key]] == [1] * 11 + [2] * 11 + [3] * 11
        assert stats["p50_ms"] == stats["p95_ms"] == 1000
        assert stats["stages"]["retrieval"]["p50_ms"] == 40
        assert stats["stages"]["packing"]["p95_ms"] == 5

    with pytest.raises(ValueError, match="timings"):
        benchmark.timed_sample("exact", 1, request, lambda *args: {**check(*args), "retrieval": 34})
    with pytest.raises(ValueError, match="timings"):
        benchmark.timed_sample("exact", 1, request, lambda *args: {**check(*args), "packing": 990})


def test_failed_attempts_and_rank_variation(monkeypatch):
    ref = [("a", 1.), ("b", .8)]
    readings = iter([(1, {}), (1, {"unfiltered_hnsw": 2})])
    monkeypatch.setattr(benchmark, "telemetry", lambda _: next(readings))

    def request(key, qid):
        result = next(results)
        if result is None:
            raise db.Unavailable("request failed") from TimeoutError()
        return result

    def check(key, qid, hits):
        return benchmark.checked_sample(ref, hits, 2, exact=False)

    results = iter([ref, ref, None, ref[:1]])
    report, samples = benchmark.measure(["1"], ["ef16"], request, check, "test")
    stats = report["variants"]["ef16"]
    assert stats["count"] == 2 and stats["failure_rate"] == 1 / 3
    assert stats["failed"] == stats["timeouts"] == stats["changed_queries"] == stats["underfilled"] == 1
    assert "ms" not in samples["ef16"][1]
    readings = iter([(1, {})])
    results = iter([ref, ref, ref[:1]])
    with pytest.raises(ValueError, match="exact ranking changed"):
        benchmark.measure(["1"], ["exact"], request, check, "test")


@pytest.mark.parametrize("after", [(2, {"unfiltered_exact": 4}), (1, {}), (1, {"unfiltered_exact": 1})])
def test_changed_collection_or_missing_search_evidence_aborts(monkeypatch, after):
    readings = iter([(1, {"unfiltered_exact": 1}), after])
    monkeypatch.setattr(benchmark, "telemetry", lambda _: next(readings))
    hits = [("a", 1.)]
    with pytest.raises(ValueError, match="collection changed|counters reset|no search path"):
        benchmark.measure(["1"], ["exact"], lambda *_: hits,
                          lambda *_: benchmark.checked_sample(hits, hits, 1, exact=True), "test")


def test_service_error_is_never_a_successful_latency():
    def unavailable(*_):
        return SimpleNamespace(status_code=503)

    def invalid(*_):
        raise db.Unavailable("Qdrant mapping changed")

    assert benchmark.timed_sample("qdrant", "1", unavailable, pytest.fail) == {"error": 503, "timeout": False}
    with pytest.raises(db.Unavailable, match="mapping changed"):
        benchmark.timed_sample("exact", "1", invalid, pytest.fail)


@pytest.mark.parametrize(("width", "ef"), [(0, [16, 64]), (-1, [16, 64]), (80, [16, 16]), (80, [0, 64])])
def test_bad_benchmark_config_leaves_failed_run(tmp_path, monkeypatch, width, ef):
    import json
    import sys
    from contextlib import nullcontext

    config = tmp_path / "experiment.json"
    config.write_text(json.dumps({"workload": "experiments/scifact-hybrid.json",
                                  "first_documents": width, "search_ef": ef}))
    out = tmp_path / "run"
    monkeypatch.setattr(benchmark, "open_index", lambda _: nullcontext(SimpleNamespace(dense=True)))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--out", str(out), "--config", str(config)])
    with pytest.raises(ValueError):
        benchmark.main()
    report = json.loads((out / "summary.json").read_bytes())
    assert report["status"] == "failed" and report["message"]
    with pytest.raises(FileExistsError):
        benchmark.main()
