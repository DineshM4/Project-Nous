import json
from hashlib import sha256

import pytest
from fastapi.testclient import TestClient

from backend.app import FIXTURES, create_app
from backend.generation import GenerationFailure, GenerationReply
from backend.indexing import ROOT, build_index
from ingestion.cli import build_bundle


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_bytes())


def test_library_and_health_are_offline(comparison_index_dir):
    client = TestClient(create_app(index_dir=comparison_index_dir, provider=lambda _: pytest.fail("provider called")))
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {"status": "ready", "mode": "fixture"}
    library = client.get("/papers")
    assert library.status_code == 200
    assert library.headers["X-Nous-Mode"] == library.json()["mode"] == "fixture"
    manifest = fixture("sources/manifest")
    assert library.json()["papers"] == [
        {"paper_version_id": p["paper_version_id"], "title": p["attribution"]["title"],
         "source_path": p["pdf"]["path"], "page_count": p["pdf"]["pin"]["page_count"]} for p in manifest["papers"]
    ]


@pytest.mark.parametrize("example", ["complete", "abstention", "invalid-citation"])
def test_shared_fixtures_over_http(comparison_index_dir, monkeypatch, example):
    monkeypatch.setenv("NOUS_FIXTURE_EXAMPLE", example)
    client = TestClient(create_app(index_dir=comparison_index_dir))
    response = client.post("/comparisons", json={"paper_version_ids": fixture("complete")["paper_version_ids"]})
    assert response.headers["X-Nous-Mode"] == "fixture"
    if example == "invalid-citation":
        expected = fixture("error")
        expected["error"]["request_id"] = response.headers["X-Request-ID"]
        assert response.status_code == 502 and response.json() == expected
    else:
        assert response.status_code == 200 and response.json() == fixture(example)


@pytest.mark.parametrize("code,status", [
    ("invalid_model_output", 502), ("rate_limited", 429), ("provider_timeout", 504),
    ("provider_failure", 502), ("provider_refusal", 502),
])
def test_failure_after_success_returns_only_error(comparison_index_dir, code, status):
    expected = fixture("complete")
    calls = []
    def provider(request):
        calls.append(request)
        if len(calls) == 1:
            return GenerationReply(json.dumps({k: expected[k] for k in ("cells", "synthesis")}), {})
        if code == "invalid_model_output":
            return GenerationReply('{"cells":', {})
        raise GenerationFailure(code)

    client = TestClient(create_app(index_dir=comparison_index_dir, provider=provider))
    selection = {"paper_version_ids": expected["paper_version_ids"]}
    first = client.post("/comparisons", json=selection)
    assert first.status_code == 200 and first.json() == expected
    failure = client.post("/comparisons", json=selection)
    assert failure.status_code == status and len(calls) == 2
    assert failure.json() == {"schema_version": 1, "error": {
        "code": code, "request_id": failure.headers["X-Request-ID"],
    }}


@pytest.mark.parametrize("size", [2, 3])
def test_fixture_index_must_match_source_metadata(tmp_path, size):
    manifest = fixture("sources/manifest")
    manifest["papers"] = manifest["papers"][:size]
    selection = {"paper_version_ids": [p["paper_version_id"] for p in manifest["papers"]]}

    def build(name):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(manifest))
        corpus = tmp_path / f"{name}-corpus"
        build_bundle(path, corpus, root=ROOT)
        build_index(corpus / "blocks.jsonl", tmp_path / name, "fixture", fixture_manifest=path)
        return tmp_path / name

    client = TestClient(create_app(index_dir=build("matching")))
    assert client.get("/healthz").status_code == 200
    assert len(client.get("/papers").json()["papers"]) == size
    assert len(client.post("/comparisons", json=selection).json()["cells"]) == 4 * size

    # The bundle is internally consistent and the paper IDs have not changed.
    manifest["papers"][0]["attribution"]["title"] = "Different source title"
    client = TestClient(create_app(index_dir=build("stale"), provider=lambda _: pytest.fail("provider called")))
    for route in ("/healthz", "/papers", "/comparisons"):
        response = client.post(route, json=selection) if route == "/comparisons" else client.get(route)
        assert response.status_code == 503
        assert response.json() == {"schema_version": 1, "error": {
            "code": "service_unavailable", "request_id": response.headers["X-Request-ID"],
        }}


def test_corrupt_index_fails_health_before_provider(comparison_index_dir, tmp_path):
    import shutil

    directory = tmp_path / "damaged-index"
    shutil.copytree(comparison_index_dir, directory)
    (directory / "documents.npy").write_bytes(b"damaged")
    client = TestClient(create_app(index_dir=directory, provider=lambda _: pytest.fail("provider called")))
    assert client.get("/healthz").status_code == 503
    response = client.post("/comparisons", json={"paper_version_ids": fixture("complete")["paper_version_ids"]})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"


@pytest.mark.parametrize("selection", [
    ["nous-synthetic-retrieval-v1", "synthetic-alpha-v1"],
    ["synthetic-beta-v1", "nous-synthetic-retrieval-v1"],
    ["synthetic-beta-v1", "nous-synthetic-retrieval-v1", "synthetic-alpha-v1"],
])
def test_field_guide_selections_use_canonical_evidence(comparison_index_dir, selection):
    client = TestClient(create_app(index_dir=comparison_index_dir))
    response = client.post("/comparisons", json={"paper_version_ids": selection})
    assert response.status_code == 200
    matrix = response.json()
    assert matrix["paper_version_ids"] == selection
    assert len(matrix["cells"]) == 4 * len(selection)
    evidence = {record["block_id"]: record for record in matrix["evidence"]}
    for cell in matrix["cells"]:
        record = evidence[cell["evidence_ids"][0]]
        assert record["paper_version_id"] == cell["paper_version_id"]
        if cell["paper_version_id"] == "nous-synthetic-retrieval-v1":
            assert record["source_link"].startswith("tests/fixtures/corpus/synthetic.pdf#page=")
            if cell["dimension_id"] == "retrieval_unit":
                assert "retrieves one passage" in record["excerpt"]


def test_source_links_serve_only_pinned_fixture_pdfs():
    client = TestClient(create_app())
    for paper in fixture("sources/manifest")["papers"]:
        pdf = paper["pdf"]
        response = client.get("/" + pdf["path"])
        assert response.status_code == 200 and response.headers["content-type"] == "application/pdf"
        assert sha256(response.content).hexdigest() == pdf["pin"]["sha256"]
    assert client.get("/tests/fixtures/comparisons/sources/manifest.json").status_code == 404


@pytest.fixture
def lexical_bundle(comparison_index_dir, tmp_path):
    from backend.lexical_index import build_pdf_lexical

    target = tmp_path / "lexical"
    build_pdf_lexical(comparison_index_dir.parent / "corpus", target,
                      fixture_manifest=FIXTURES / "sources/manifest.json")
    return target


def test_search_same_ranking_two_budgets(lexical_bundle, monkeypatch):
    from backend import search
    from backend.lexical_index import open_lexical
    from backend.retrieval import search as rank

    body = {"bundle_id": "demo", "query": "  retrieval inference  ", "k": 5}
    with open_lexical(lexical_bundle) as index:
        expected = rank(index, body["query"], top_k=5)
    with TestClient(search.create_app({"demo": lexical_bundle})) as client:
        monkeypatch.setattr(search, "open_lexical", lambda *_: pytest.fail("reverified on request"))
        health = client.get("/healthz?bundle_id=demo")
        assert health.json()["bundles"] == {"demo": expected["bundle_id"]}
        wide = client.post("/search", json={**body, "context_bytes": 32768})
        assert wide.status_code == 200
        full = wide.json()
        assert wide.headers["X-Request-ID"] == full["request_id"]
        assert full["config"]["query"] == "retrieval inference"
        assert full["config"]["mode"] == "lexical"
        assert full["bundle_id"] == expected["bundle_id"]
        assert full["generation"] == full["citation_validation"] == "not_run"
        assert full["retrieval_ms"] >= 0 and full["packing_ms"] >= 0
        assert [(h["passage_id"], h["score"]) for h in full["results"]] == [
            (h["passage_id"], h["score"]) for h in expected["results"]]
        assert len(full["results"]) >= 2
        assert full["context"]["supplied_ids"] == [h["passage_id"] for h in full["results"]]
        cap = full["context"]["decisions"][0]["trial_bytes"]
        tight = client.post("/search", json={**body, "context_bytes": cap}).json()
        assert tight["request_id"] != full["request_id"]
        assert tight["results"] == full["results"]
        trace = tight["context"]
        assert trace["supplied_ids"] == [full["results"][0]["passage_id"]]
        assert trace["used_bytes"] == len(trace["serialized"].encode()) == cap
        assert trace["decisions"][1]["decision"] == "over_budget"
        assert trace["decisions"][1]["trial_bytes"] > cap
        assert json.loads(trace["serialized"])["blocks"][0]["text"] == full["results"][0]["text"]


def test_search_worker_connections_filters_and_empty_results(lexical_bundle):
    from concurrent.futures import ThreadPoolExecutor
    from backend.search import create_app as search_app

    with TestClient(search_app({"demo": lexical_bundle})) as client:
        body = {"bundle_id": "demo", "query": "inference", "document_ids": ["synthetic-alpha-v1"]}
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(lambda _: client.post("/search", json=body), range(8)))
        assert all(r.status_code == 200 for r in responses)
        assert len({r.headers["X-Request-ID"] for r in responses}) == 8
        for r in responses:
            data = r.json()
            assert data["config"]["context_bytes"] == 3200 and data["config"]["k"] == 10
            assert {h["document_id"] for h in data["results"]} == {"synthetic-alpha-v1"}
        assert client.post("/search", json={**body, "document_ids": ["missing"]}).status_code == 422
        empty = client.post("/search", json={**body, "query": "zzzxnohits"}).json()
        assert empty["results"] == empty["context"]["decisions"] == []
        small = client.post("/search", json={**body, "context_bytes": 13}).json()
        assert small["results"] and small["context"]["supplied_ids"] == []


def test_search_corrupt_or_changed_snapshot_fails_closed(lexical_bundle, tmp_path):
    import shutil
    from backend.search import create_app as search_app

    damaged = tmp_path / "corrupt"
    shutil.copytree(lexical_bundle, damaged)
    (damaged / "index.sqlite").write_bytes(b"corrupt")
    with TestClient(search_app({"ok": lexical_bundle, "bad": damaged})) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/healthz?bundle_id=bad").status_code == 503
        (lexical_bundle / "bundle.json").write_text("{}")
        assert client.get("/healthz").status_code == 503
        for alias in ("bad", "ok"):
            r = client.post("/search", json={"bundle_id": alias, "query": "example"})
            assert r.status_code == 503 and str(tmp_path) not in r.text
            assert r.json()["error"]["request_id"] == r.headers["X-Request-ID"]


def test_lab_uses_verified_search_without_comparison_or_provider(lexical_bundle, tmp_path):
    api = create_app(index_dir=tmp_path / "missing", provider=lambda _: pytest.fail("provider called"),
                     search_bundles={"fixture": lexical_bundle, "missing": tmp_path / "missing"})
    with TestClient(api) as client:
        assert client.get("/healthz").status_code == 503
        health = client.get("/search/healthz").json()
        catalog = client.get("/search/catalog").json()
        assert len(catalog) == 1
        corpus = catalog[0]
        assert corpus["alias"] == "fixture"
        assert corpus["bundle_id"] == health["bundles"]["fixture"]
        assert corpus["dataset_id"] == "nous-fixture"
        assert {p["id"]: p["title"] for p in corpus["papers"]} == {
            p["paper_version_id"]: p["attribution"]["title"] for p in fixture("sources/manifest")["papers"]
        }
        body = {"bundle_id": "fixture", "query": "inference", "document_ids": ["synthetic-alpha-v1"]}
        response = client.post("/search", json=body)
        assert response.status_code == 200 and "X-Nous-Mode" not in response.headers
        assert response.json()["bundle_id"] == corpus["bundle_id"]
        assert response.json()["generation"] == "not_run"
        assert {h["document_id"] for h in response.json()["results"]} == {"synthetic-alpha-v1"}
        bad = client.post("/search", json={**body, "mode": "dense"})
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "unsupported_backend"
        assert bad.headers["X-Request-ID"] == bad.json()["error"]["request_id"]
        (lexical_bundle / "bundle.json").write_text("{}")
        assert client.get("/search/catalog").json() == []
        assert client.post("/search", json=body).status_code == 503


def test_default_alias_rejects_a_valid_bundle_with_wrong_corpus_or_mode(lexical_bundle, monkeypatch):
    from backend import search

    monkeypatch.setattr(search, "DEFAULT_BUNDLES", {
        "fixture": (lexical_bundle, "nous-fixture"),
        "scifact": (lexical_bundle, "beir-scifact"),
        "fixture-dense": (lexical_bundle, "nous-fixture"),
    })
    with TestClient(search.create_app()) as client:
        assert [b["alias"] for b in client.get("/search/catalog").json()] == ["fixture"]
        for alias in ("scifact", "fixture-dense"):
            assert client.get("/healthz", params={"bundle_id": alias}).status_code == 503
            assert client.post("/search", json={"bundle_id": alias, "query": "inference"}).status_code == 503


def test_default_fixture_rejects_changed_attribution(tmp_path, monkeypatch):
    from backend import search
    from backend.lexical_index import build_pdf_lexical

    data = fixture("sources/manifest")
    data["papers"][0]["attribution"]["title"] = "Stale title"
    manifest = tmp_path / "changed.json"
    manifest.write_text(json.dumps(data))
    build_bundle(manifest, tmp_path / "corpus", root=ROOT)
    target = tmp_path / "index"
    build_pdf_lexical(tmp_path / "corpus", target, fixture_manifest=manifest)
    monkeypatch.setattr(search, "DEFAULT_BUNDLES", {"fixture": (target, "nous-fixture")})
    with TestClient(search.create_app()) as client:
        assert client.get("/healthz").status_code == 503
        assert client.get("/search/catalog").json() == []
