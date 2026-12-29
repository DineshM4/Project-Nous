"""The opt-in test creates and removes its own uniquely named local collection."""

import os
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import json

import numpy as np

import pytest

from backend import dense, indexing, qdrant_index as db, retrieval
from backend.app import create_app
from backend.indexing import open_index
from tests.synthetic import assert_exact_hits, local_client, require_test_qdrant, unit_vectors


@pytest.mark.parametrize("fault", [
    "duplicate", "negative", "outside", "boolean", "payload", "filter", "nan", "score", "missing", "too_many",
])
def test_reject_bad_hits_without_a_server(fault):
    rows = dense.DenseRows(("a", "b"), ("p", "q"))
    index = SimpleNamespace(dense=rows, manifest={"bundle_id": "test", "source": {"dataset_id": "toy"},
                                                  "dense": {"encoder": {"width": 2}}})
    vector = np.eye(2, dtype=np.float32)
    rows.hashes = tuple(db._hashes(index, range(2), vector))
    point = SimpleNamespace(id=0, payload=db.payload(index, 0), score=1., vector=vector[0].tolist())
    vector = vector[:1]
    assert db._checked_hits(index, [point], vector, 1, ["p"]) == [("a", 1.)]
    if fault in ("negative", "outside", "boolean"):
        point.id = {"negative": -1, "outside": 2, "boolean": False}[fault]
    elif fault == "payload":
        point.payload["passage_id"] = "b"
    elif fault in ("nan", "score", "missing"):
        point.score = {"nan": float("nan"), "score": .95, "missing": None}[fault]
    with pytest.raises(db.Unavailable):
        db._checked_hits(index, [point, point] if fault == "duplicate" else [point], vector,
                         0 if fault == "too_many" else 2 if fault == "duplicate" else 1, ["q"] if fault == "filter" else ["p"])


live = pytest.mark.skipif(os.getenv("NOUS_QDRANT_TEST") != "1", reason="requires isolated local Qdrant")


@live
@pytest.mark.optional
def test_interrupted_upload_ties_and_corruption(tmp_path, monkeypatch):
    require_test_qdrant()
    from qdrant_client import models

    base, target = tmp_path / "base", tmp_path / "test"
    docs = {k: dict(attribution=k, license="synthetic", reuse="test") for k in ("p", "q")}
    passages = []
    for i in range(300):
        doc, text = "pq"[i % 2], f"Test {i}"
        passages.append(dict(passage_id=f"{i:03}", document_id=doc, text=text,
                             content_sha256=sha256(text.encode()).hexdigest(),
                             locator=dict(kind="dataset_record", record_id=doc)))
    indexing.build_lexical(base, {"dataset_id": "synthetic"}, docs, passages)
    monkeypatch.setattr(dense, "encode", unit_vectors)
    monkeypatch.setattr(dense, "available", lambda *_: True)
    service = db.client()
    upsert = service.upsert

    def interrupt(*a, **kw):
        assert upsert(*a, **kw).status == "completed"
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(service, "upsert", interrupt)
        with pytest.raises(KeyboardInterrupt):
            indexing.add_dense(base, target)
    old = json.loads((tmp_path / ".test.pending.json").read_text())["manifest"]
    assert service.count(db.collection(old), exact=True).count == dense.MINILM["batch_size"]
    meta = indexing.add_dense(base, target)
    name = db.collection(meta)
    body = dict(bundle_alias="s", mode="dense", query="test", k=1)
    try:
        assert not service.collection_exists(db.collection(old))
        assert indexing.add_dense(base, target) == meta
        with open_index(target) as index:
            assert db.verify(index)["indexed"] == 300
            for docs, expected in [(None, "000"), (["q"], "001")]:
                run = retrieval.search(index, "test", mode="dense", top_k=1, document_ids=docs)
                assert run["results"][0]["passage_id"] == expected
            last = len(index.dense.ids) - 1
            service.set_payload(name, payload={"passage_id": "wrong"}, points=[last], wait=True)
            with local_client(create_app({"s": target})) as api:
                assert api.get("/search/catalog").json()[0]["modes"] == ["lexical"]
                assert api.post("/search", json=body).status_code == 503
                assert api.post("/search", json={**body, "mode": "lexical"}).status_code == 200
            service.upsert(name, points=[models.PointStruct(id=last, vector=[0., 1.] + [0.] * 382,
                                                            payload=db.payload(index, last))], wait=True)
            with pytest.raises(db.Stale, match="vector mismatch"):
                db.verify(index)
            assert index.qdrant_collection is None
        try:
            service.update_collection(name, metadata={"bundle_id": "unrelated"})
            with pytest.raises(db.Stale, match="unrelated"):
                db.remove_owned(meta)
            assert service.count(name, exact=True).count == 300
            with pytest.raises(db.Stale):
                indexing.add_dense(base, target)
        finally:
            service.update_collection(name, metadata=db.ownership(meta))
    finally:
        db.remove_owned(meta)
    assert not service.collection_exists(name)


@live
@pytest.mark.optional
def test_scifact_search_and_filters():
    require_test_qdrant()
    bundle = Path("work/scifact-dense")
    with open_index(bundle) as index:
        rows = index.dense
        report = db.verify(index)
        assert report["indexed"] == report["points"] == len(rows.ids) > db.SCAN_ROWS
        # Offline oracle only. This is a read-only check on the large collection.
        matrix = np.concatenate([db.candidates(index, [
            dict(passage_id=key, document_id=doc) for key, doc in
            zip(rows.ids[i:i + db.BATCH], rows.document_ids[i:i + db.BATCH], strict=True)])
            for i in range(0, len(rows.ids), db.BATCH)])
        scores = matrix @ matrix[0]
        selected = list(dict.fromkeys(rows.document_ids))[:80]
        for docs in (None, selected):
            ref = sorted(((key, float(score)) for key, doc, score in zip(rows.ids, rows.document_ids, scores, strict=True)
                          if docs is None or doc in docs), key=lambda hit: (-hit[1], hit[0]))
            assert_exact_hits(ref, db.query(index, matrix[:1], 10, docs), 10)
            hits = db.query(index, matrix[:1], 10, docs, ef=db.SEARCH_EF)
            assert len(hits) == 10
            if docs:
                assert len(selected) < len(ref) < db.SCAN_ROWS
                assert {key for key, _ in hits} == {key for key, _ in ref[:10]}
            result = retrieval.search(index, "memory loss", mode="hybrid", dense_backend="qdrant", document_ids=docs)
            assert result["qdrant"] == {"collection": report["collection"], "exact": False, "ef": db.SEARCH_EF}
            assert all(hit["document_id"] in (docs or rows.document_ids) for hit in result["results"])


@pytest.mark.parametrize("port", ["", "6333", "06333", "65536"])
def test_live_tests_reject_missing_or_production_port(monkeypatch, port):
    monkeypatch.setenv("NOUS_QDRANT_TEST", "1")
    monkeypatch.setenv("NOUS_QDRANT_PORT", port)
    with pytest.raises(RuntimeError, match="dedicated test port"):
        require_test_qdrant()


def test_empty_filter_never_becomes_global_search():
    with pytest.raises(ValueError, match="empty"):
        db.query(None, None, 10, [])


@pytest.mark.parametrize("operation", ["verify", "read"])
def test_failed_qdrant_operation_invalidates_verification(monkeypatch, operation):
    rows = dense.DenseRows(("a",), ("p",), hashes=(b"old",))
    index = SimpleNamespace(dense=rows, manifest={}, qdrant_collection="test")
    monkeypatch.setattr(db, "_binding", lambda _: ({}, "test", {}))
    monkeypatch.setattr(db, "client", object)

    def broken(*args):
        raise TypeError("internal fault")

    monkeypatch.setattr(db, "_check", broken)
    with pytest.raises(TypeError, match="internal fault"):
        if operation == "verify":
            db.verify(index)
        else:
            with db._verified(index):
                broken()
    assert index.qdrant_collection is None and rows.hashes is None
