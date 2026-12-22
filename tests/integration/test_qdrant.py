"""The opt-in test creates and removes its own uniquely named local collection."""

import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from backend import qdrant_index as db
from backend.app import create_app
from backend.indexing import open_index
from tests.synthetic import assert_exact_hits, local_client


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
            with local_client(create_app({"s": bundle})) as api:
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
            with local_client(create_app({"s": bundle})) as api, monkeypatch.context() as patch:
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
                assert_exact_hits(ref, hits, 10)
            assert len(selected) < len(eligible) < db.SCAN_ROWS
            hits = db.query(index, rows.vectors[:1], 10, selected, ef=db.SEARCH_EF)
            assert len(hits) == 10
            assert {key for key, _ in hits} == {key for key, _ in ref[:10]}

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


def test_empty_filter_never_becomes_global_search():
    with pytest.raises(ValueError, match="empty"):
        db.query(None, None, 10, [])
