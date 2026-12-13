"""The opt-in test creates and removes its own uniquely named local collection."""

import os
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend import qdrant_index as db
from backend.lexical_index import open_lexical
from backend.search import create_app


def test_boundary_and_short_filter():
    ref = [("a", 1.), ("b", .9), ("c", .9 - db.TOL / 2)]
    result = db.fidelity(ref, [ref[0], ref[2]], 2, exact=True)
    assert result == {"overlap": .5, "adjusted": 1., "ambiguous": True}
    assert db.fidelity(ref, ref[:2], 10)["overlap"] == pytest.approx(2 / 3)
    assert db.fidelity([], [], 10) is None
    for invalid in ([ref[0]], ref[1:], [ref[0], ref[0]], [ref[0], ("b", .89)]):
        with pytest.raises(ValueError):
            db.fidelity(ref, invalid, 2, exact=True)


@pytest.mark.skipif(os.getenv("NOUS_QDRANT_TEST") != "1", reason="requires local Qdrant and SciFact dense bundle")
def test_projection(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "STATE", tmp_path)
    monkeypatch.setattr(db, "CONFIG", {**db.CONFIG, "test": uuid4().hex})
    bundle = Path("work/scifact-dense")
    with open_lexical(bundle) as index, TestClient(create_app({"s": bundle})) as api:
        meta, rows, service = index.manifest, index.dense, db.client()
        name = db.collection(meta)
        request = {"bundle_id": "s", "mode": "dense", "dense_backend": "qdrant", "query": "memory loss"}
        assert not service.collection_exists(name)
        upsert = service.upsert

        def interrupt(*args, **kwargs):
            assert upsert(*args, **kwargs).status == "completed"
            raise KeyboardInterrupt

        try:
            with monkeypatch.context() as patch:
                patch.setattr(service, "upsert", interrupt)
                with pytest.raises(KeyboardInterrupt):
                    db.build(index)
            assert service.count(name).count == 128
            assert not db.available(meta)
            assert api.post("/search", json=request).status_code == 503
            report = db.build(index)
            assert db.build(index) == report
            assert report["stats"]["indexed"] == len(rows.ids)
            assert api.get("/search/catalog").json()[0]["dense_backends"] == list(db.BACKENDS)
            for docs in (None, list(rows.parents[1:6])):
                allowed = None if docs is None else list(rows.ids[1:6])
                vector = rows.vectors[:1]
                ref = rows.nearest(vector, len(rows.ids), allowed)
                hits = db.query(service, name, index, vector, 10, docs)
                assert db.fidelity(ref, hits, 10, exact=True)["adjusted"] == 1
                response = api.post("/search", json={**request, "mode": "hybrid", "document_ids": docs})
                assert response.status_code == 200
                result = response.json()
                assert result["qdrant"] == {"collection": name, "exact": False, "ef": db.SEARCH_EF}
                assert all(hit["passage_id"] in (allowed or rows.ids) for hit in result["results"])

            selected = list(rows.parents[:80])
            ref = rows.nearest(rows.vectors[:1], 80, rows.ids[:80])
            hits = db.query(service, name, index, rows.vectors[:1], 10, selected, ef=db.SEARCH_EF)
            assert db.fidelity(ref, hits, 10)["overlap"] == 1

            # Preserve the point count while invalidating the published mapping.
            service.set_payload(name, payload={"passage_id": "wrong"}, points=[0], wait=True)
            assert not db.available(meta)
            assert api.post("/search", json=request).status_code == 503
            assert api.post("/search", json={**request, "dense_backend": "numpy"}).status_code == 200
            assert api.get("/search/catalog").json()[0]["dense_backends"] == ["numpy"]
            repaired = db.build(index, rebuild=True)
            assert repaired["generation"] != report["generation"] and db.available(meta)
            service.update_collection(name, metadata={"generation": "stale", "bundle_id": meta["bundle_id"]})
            assert not db.available(meta)
        finally:
            if service.collection_exists(name):
                service.delete_collection(name)


@pytest.mark.parametrize("hits", [
    [("b", 1.), ("a", .9)],
    [("a", float("nan")), ("b", .9)],
])
def test_exact_parity_requires_finite_scores_for_the_correct_ids(hits):
    with pytest.raises(ValueError, match="exact parity"):
        db.fidelity([("a", 1.), ("b", .9)], hits, 2, exact=True)


def test_empty_filter_never_becomes_global_search():
    with pytest.raises(ValueError, match="empty"):
        db.query(None, "unused", None, None, 10, [])


@pytest.mark.parametrize(("width", "ef"), [(0, [16, 64]), (-1, [16, 64]), (80, [16, 16]), (80, [0, 64])])
def test_bad_benchmark_config_leaves_failed_run(tmp_path, monkeypatch, width, ef):
    import json
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from eval import qdrant_benchmark

    config = tmp_path / "experiment.json"
    config.write_text(json.dumps({"workload": "experiments/scifact-hybrid.json",
                                  "first_documents": width, "search_ef": ef}))
    out = tmp_path / "run"
    monkeypatch.setattr(qdrant_benchmark, "open_lexical", lambda _: nullcontext(SimpleNamespace(dense=True)))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--out", str(out), "--config", str(config)])
    with pytest.raises(ValueError):
        qdrant_benchmark.main()
    report = json.loads((out / "summary.json").read_bytes())
    assert report["status"] == "failed" and report["message"]
    with pytest.raises(FileExistsError):
        qdrant_benchmark.main()
