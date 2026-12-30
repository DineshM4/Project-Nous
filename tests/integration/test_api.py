import json
from hashlib import sha256

import pytest
from tests.synthetic import local_client, unit_vectors

from backend import registry
from backend.app import create_app
from ingestion import ingest_papers


def test_source_links_serve_only_pinned_fixture_pdfs(tmp_path, monkeypatch):
    from backend import app

    manifest = ingest_papers.pdf_manifest(ingest_papers.FIXTURE)
    with local_client(create_app({})) as client:
        for paper in manifest.papers:
            response = client.get("/" + paper.pdf.path)
            assert response.status_code == 200 and response.headers["content-type"] == "application/pdf"
            assert sha256(response.content).hexdigest() == paper.pdf.pin.sha256
        assert client.get("/tests/fixtures/search/manifest.json").status_code == 404
        monkeypatch.setattr(app, "ROOT", tmp_path)
        path = manifest.papers[0].pdf.path
        assert client.get("/" + path).status_code == 503
        (tmp_path / path).parent.mkdir(parents=True)
        (tmp_path / path).write_bytes(b"changed")
        assert client.get("/" + path).status_code == 503


def test_search_same_ranking_two_budgets(toy_counter, lexical_bundle, monkeypatch):
    from backend.indexing import open_index
    from backend.retrieval import search as rank

    body = {"bundle_alias": "demo", "query": "  retrieval inference  ", "k": 5}
    with open_index(lexical_bundle) as index:
        expected = rank(index, body["query"], top_k=5)
    with local_client(create_app({"demo": lexical_bundle})) as client:
        monkeypatch.setattr(registry, "open_index", lambda *_: pytest.fail("reverified on request"))
        health = client.get("/search/healthz?bundle_alias=demo")
        assert health.json()["bundles"] == {"demo": expected["bundle_id"]}
        wide = client.post("/search", json={**body, "context_tokens": 32768})
        assert wide.status_code == 200
        full = wide.json()
        assert wide.headers["X-Request-ID"] == full["request_id"]
        assert full["config"]["query"] == "retrieval inference"
        assert full["config"]["mode"] == "lexical"
        assert full["bundle_id"] == expected["bundle_id"]
        assert {"generation", "citation_validation"}.isdisjoint(full)
        assert full["retrieval_ms"] >= 0 and full["packing_ms"] >= 0
        assert [(h["passage_id"], h["score"]) for h in full["results"]] == [
            (h["passage_id"], h["score"]) for h in expected["results"]]
        assert len(full["results"]) >= 2
        hits = full["results"]
        assert hits[2]["text"] == hits[3]["text"] and hits[2]["locator"] != hits[3]["locator"]
        duplicate = full["context"]["decisions"][3]
        assert duplicate["duplicate_of"] == hits[2]["passage_id"] and duplicate["evidence_id"] is None
        assert full["context"]["supplied_ids"] == [hits[i]["passage_id"] for i in (0, 1, 2, 4)]
        cap = full["context"]["decisions"][0]["attempts"][0]["trial_tokens"]
        tight = client.post("/search", json={**body, "context_tokens": cap}).json()
        assert tight["request_id"] != full["request_id"]
        assert tight["results"] == full["results"]
        trace = tight["context"]
        assert trace["supplied_ids"] == [full["results"][0]["passage_id"]]
        assert trace["used_tokens"] == cap
        assert trace["decisions"][1]["decision"] == "over_budget"
        assert trace["decisions"][1]["attempts"][0]["trial_tokens"] > cap
        assert json.loads(trace["serialized"])["blocks"][0]["text"] == full["results"][0]["text"]


def test_search_worker_connections_filters_and_empty_results(lexical_bundle):
    from concurrent.futures import ThreadPoolExecutor

    with local_client(create_app({"demo": lexical_bundle})) as client:
        body = {"bundle_alias": "demo", "query": "inference", "document_ids": ["synthetic-alpha-v1"]}
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(lambda _: client.post("/search", json=body), range(8)))
        assert all(r.status_code == 200 for r in responses)
        assert len({r.headers["X-Request-ID"] for r in responses}) == 8
        for r in responses:
            data = r.json()
            assert data["config"]["context_tokens"] == 1024 and data["config"]["k"] == 10
            assert {h["document_id"] for h in data["results"]} == {"synthetic-alpha-v1"}
        assert client.post("/search", json={**body, "document_ids": ["missing"]}).status_code == 422
        empty = client.post("/search", json={**body, "query": "zzzxnohits"}).json()
        assert empty["results"] == empty["context"]["decisions"] == []
        small = client.post("/search", json={**body, "context_tokens": 13}).json()
        assert small["results"] and small["context"]["supplied_ids"] == []


def test_search_corrupt_or_changed_snapshot_fails_closed(lexical_bundle, tmp_path):
    import shutil

    damaged = tmp_path / "corrupt"
    shutil.copytree(lexical_bundle, damaged)
    (damaged / "index.sqlite").write_bytes(b"corrupt")
    with local_client(create_app({"ok": lexical_bundle, "bad": damaged})) as client:
        assert client.get("/search/healthz").status_code == 200
        assert client.get("/search/healthz?bundle_alias=bad").status_code == 503
        (lexical_bundle / "bundle.json").write_text("{}")
        assert client.get("/search/healthz").status_code == 503
        assert client.get("/search/catalog").json() == []
        for alias in ("bad", "ok"):
            r = client.post("/search", json={"bundle_alias": alias, "query": "example"})
            assert r.status_code == 503 and str(tmp_path) not in r.text
            assert r.json()["error"]["request_id"] == r.headers["X-Request-ID"]


def test_lab_uses_verified_bundles_only(lexical_bundle, tmp_path):
    api = create_app({"fixture": lexical_bundle, "missing": tmp_path / "missing"})
    with local_client(api) as client:
        assert client.get("/search/healthz?bundle_alias=missing").status_code == 503
        health = client.get("/search/healthz").json()
        catalog = client.get("/search/catalog").json()
        assert len(catalog) == 1
        corpus = catalog[0]
        assert corpus["bundle_alias"] == "fixture"
        assert corpus["bundle_id"] == health["bundles"]["fixture"]
        assert len(corpus["bundle_id"]) == 64
        assert (corpus["document_count"], corpus["passage_count"]) == (3, 20)
        assert corpus["dataset_id"] == "nous-fixture"
        assert {p["id"]: p["title"] for p in corpus["papers"]} == {
            p["paper_version_id"]: p["attribution"]["title"] for p in ingest_papers.pdf_manifest(ingest_papers.FIXTURE).model_dump(mode="json")["papers"]
        }
        body = {"bundle_alias": "fixture", "query": "inference", "document_ids": ["synthetic-alpha-v1"]}
        response = client.post("/search", json=body)
        assert response.status_code == 200
        config = response.json()["config"]
        assert config["bundle_alias"] == "fixture" and "bundle_id" not in config
        assert response.json()["bundle_id"] == corpus["bundle_id"]
        assert {h["document_id"] for h in response.json()["results"]} == {"synthetic-alpha-v1"}
        bad = client.post("/search", json={**body, "mode": "dense"})
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "unsupported_backend"


def test_default_alias_rejects_a_valid_bundle_with_wrong_corpus_or_mode(lexical_bundle, monkeypatch, tmp_path):

    monkeypatch.setattr(registry, "DEFAULT_BUNDLES", {
        "fixture": ("nous-fixture", tmp_path / "missing", lexical_bundle),
        "scifact": ("beir-scifact", tmp_path / "missing", lexical_bundle),
        "wrong": ("nous-fixture", lexical_bundle, None),
    })
    with local_client(create_app()) as client:
        assert [b["bundle_alias"] for b in client.get("/search/catalog").json()] == ["fixture"]
        for alias in ("scifact", "wrong"):
            assert client.get("/search/healthz", params={"bundle_alias": alias}).status_code == 503
            assert client.post("/search", json={"bundle_alias": alias, "query": "inference"}).status_code == 503


def test_default_fixture_rejects_changed_attribution(lexical_bundle, tmp_path, monkeypatch):
    data = ingest_papers.pdf_manifest(ingest_papers.FIXTURE).model_dump(mode="json")
    data["papers"][0]["attribution"]["title"] = "New title"
    manifest = tmp_path / "tests/fixtures/search/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(data))
    monkeypatch.setattr(ingest_papers, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "DEFAULT_BUNDLES", {"fixture": ("nous-fixture", tmp_path / "missing", lexical_bundle)})
    with local_client(create_app()) as client:
        assert client.get("/search/healthz").status_code == 503
        assert client.get("/search/catalog").json() == []


def test_collection_uses_one_verified_snapshot_per_startup(lexical_bundle, tmp_path, monkeypatch, service):
    from backend import dense, indexing, qdrant_index

    monkeypatch.setattr(dense, "encode", unit_vectors)
    monkeypatch.setattr(dense, "available", lambda *a: True)
    vectors = tmp_path / "dense"
    meta = indexing.add_dense(lexical_bundle, vectors)
    monkeypatch.setattr(registry, "DEFAULT_BUNDLES", {"fixture": (ingest_papers.FIXTURE, vectors, lexical_bundle)})
    api = create_app()
    with local_client(api) as client:
        item, = client.get("/search/catalog").json()
        assert item["bundle_alias"] == "fixture" and item["bundle_id"] == meta["bundle_id"]
        run = client.post("/search", json={"bundle_alias": "fixture", "query": "time", "mode": "hybrid"}).json()
        assert run["bundle_id"] == item["bundle_id"] and run["config"]["mode"] == "hybrid"
        (vectors / "documents.npy").write_bytes(b"broken")
        assert client.post("/search", json={"bundle_alias": "fixture", "query": "time"}).status_code == 503
    with local_client(api) as client:
        fallback, = client.get("/search/catalog").json()
        assert fallback["bundle_alias"] == "fixture" and fallback["modes"] == ["lexical"]
        assert fallback["bundle_id"] == json.loads((lexical_bundle / "bundle.json").read_bytes())["bundle_id"]


def test_malformed_body_and_request_id_ownership():
    with local_client(create_app({})) as client:
        ids = set()
        for _ in range(2):
            response = client.post("/search", content="{",
                                   headers={"Content-Type": "application/json", "X-Request-ID": "caller"})
            assert response.status_code == 422
            request_id = response.headers["X-Request-ID"]
            assert response.json()["error"]["request_id"] == request_id
            ids.add(request_id)
        assert len(ids) == 2 and "caller" not in ids


def test_missing_frontend_build_preserves_search(lexical_bundle, tmp_path):
    with local_client(create_app({"fixture": lexical_bundle}, frontend_dist=tmp_path)) as client:
        assert client.get("/").status_code == 503
        assert client.get("/search/healthz").status_code == 200
        assert client.post("/search", json={"bundle_alias": "fixture", "query": "inference"}).status_code == 200


@pytest.mark.parametrize(("updates", "code"), [
    ({"query": "  "}, "invalid_request"),
    ({"query": "a" * 1025}, "invalid_request"),
    ({"document_ids": []}, "invalid_request"),
    ({"document_ids": ["d"] * 101}, "invalid_request"),
    ({"bundle_alias": "../papers"}, "invalid_request"),
    ({"bundle_alias": "unknown"}, "unknown_bundle"),
    ({"k": True}, "invalid_request"),
    ({"k": 51}, "invalid_request"),
    ({"context_tokens": 9}, "invalid_request"),
    ({"context_tokens": 32769}, "invalid_request"),
    ({"expansion": "recursive"}, "invalid_request"),
    ({"mmr_lambda": 1.1}, "invalid_request"),
    ({"mode": "hybrid"}, "unsupported_backend"),
    ({"dense_backend": "qdrant"}, "unsupported_backend"),
    ({"path": "/tmp/secret"}, "invalid_request"),
])
def test_invalid_search_configuration(updates, code):
    with local_client(create_app({})) as client:
        response = client.post("/search", json={"query": "test", "bundle_alias": "test", **updates},
                               headers={"X-Request-ID": "caller"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["request_id"] == response.headers["X-Request-ID"] != "caller"
    assert error["code"] == code
    assert "/tmp/secret" not in response.text


def test_missing_collection_recovers_and_bad_manifest_is_isolated(lexical_bundle, tmp_path, service, monkeypatch):
    from backend import dense, indexing, qdrant_index

    monkeypatch.setattr(dense, "encode", unit_vectors)
    monkeypatch.setattr(dense, "available", lambda *_: True)
    path = tmp_path / "v4"
    meta = indexing.add_dense(lexical_bundle, path)
    name = qdrant_index.collection(meta)
    config = service.configs.pop(name)
    app = create_app({"d": path, "lex": lexical_bundle})
    with local_client(app) as api:
        for healthy in (False, True):
            caps = api.get("/search/healthz").json()["capabilities"]["d"]
            assert caps["vector_error"] == (None if healthy else "collection_missing")
            assert bool(caps["dense_backends"]) == healthy
            assert api.post("/search", json=dict(bundle_alias="d", query="time")).json()["bundle_id"] == meta["bundle_id"]
            assert api.post("/search", json=dict(bundle_alias="d", query="time", mode="dense")).status_code == (
                200 if healthy else 503)
            service.configs[name] = config
    (path / "bundle.json").write_text(json.dumps(dict(meta, dense=None)))
    with local_client(app) as api:
        assert [x["bundle_alias"] for x in api.get("/search/catalog").json()] == ["lex"]


def test_apps_have_independent_bundle_lifetimes(lexical_bundle):
    with local_client(create_app({"first": lexical_bundle})) as first:
        with local_client(create_app({"second": lexical_bundle})) as second:
            assert set(first.get("/search/healthz").json()["bundles"]) == {"first"}
            assert set(second.get("/search/healthz").json()["bundles"]) == {"second"}
        assert set(first.get("/search/healthz").json()["bundles"]) == {"first"}


def test_failed_reader_releases_build():
    bundles = registry.BundleRegistry({})
    entry = object()
    bundles.restore("demo", entry)
    with pytest.raises(RuntimeError, match="search failed"):
        with bundles.read("demo") as current:
            assert current is entry
            with pytest.raises(registry.CollectionBusy):
                bundles.detach("demo")
            raise RuntimeError("search failed")
    assert bundles.detach("demo") is entry
    assert bundles.get("demo") is None


def test_marked_pdf_preserves_original_and_rejects_other_pages(lexical_bundle, toy_counter):
    import pymupdf

    with local_client(create_app({"demo": lexical_bundle})) as client:
        run = client.post("/search", json={"bundle_alias": "demo", "query": "generator reads"}).json()
        hit = next(h for h in run["results"] if "plain text" in h["text"])
        path = f"/search/pdf/demo/{run['bundle_id']}/{hit['passage_id']}/2"
        original = "/" + hit["locator"]["source_link"].split("#")[0]
        source = client.get(original).content
        assert client.get(path + "?original=true").content == source
        result = client.get(path)
        assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
        with pymupdf.open(stream=result.content, filetype="pdf") as marked, pymupdf.open(stream=source, filetype="pdf") as pdf:
            assert [page.get_text() for page in marked] == [page.get_text() for page in pdf]
            assert marked[0].first_annot is None
            page = marked[1]
            highlight, = page.annots()
            assert highlight.type[1] == "Highlight"
            assert hit["text"] in page.get_textbox(highlight.rect)
        assert client.get(original).content == source
        assert client.get(path[:-1] + "1").status_code == 404
        assert client.get(path.replace(run["bundle_id"], "stale")).status_code == 409
        assert client.get(path.replace(hit["passage_id"], "unknown")).status_code == 404
