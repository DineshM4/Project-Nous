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
