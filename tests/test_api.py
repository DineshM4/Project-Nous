import pytest
from fastapi.testclient import TestClient

from backend.app import create_app


@pytest.mark.parametrize("payload", [
    {}, {"paper_version_ids": []}, {"paper_version_ids": ["synthetic-alpha-v1"]},
    {"paper_version_ids": ["synthetic-alpha-v1"] * 2}, {"paper_version_ids": ["a", "b", "c", "d"]},
    {"paper_version_ids": ["synthetic-alpha-v1", "missing"]},
    {"paper_version_ids": ["synthetic-alpha-v1", "synthetic-beta-v1"], "dimensions": ["custom"]},
])
def test_reject_selection_before_provider_or_bundle_access(tmp_path, payload):
    client = TestClient(create_app(index_dir=tmp_path, provider=lambda _: pytest.fail("provider called")))
    response = client.post("/comparisons", json=payload)
    assert response.status_code == 422
    assert response.json() == {"schema_version": 1, "error": {
        "code": "invalid_request", "request_id": response.headers["X-Request-ID"],
    }}


def test_malformed_body_and_request_id_ownership(tmp_path):
    client = TestClient(create_app(index_dir=tmp_path))
    ids = set()
    for _ in range(2):
        response = client.post("/comparisons", content="{",
                               headers={"Content-Type": "application/json", "X-Request-ID": "caller"})
        assert response.status_code == 422
        request_id = response.headers["X-Request-ID"]
        assert request_id == response.json()["error"]["request_id"]
        ids.add(request_id)
    assert len(ids) == 2 and "caller" not in ids


def test_unusable_bundle_returns_unavailable(tmp_path):
    client = TestClient(create_app(index_dir=tmp_path, provider=lambda _: pytest.fail("provider called")))
    selection = {"paper_version_ids": ["synthetic-alpha-v1", "synthetic-beta-v1"]}
    for response in (client.get("/healthz"), client.get("/papers"), client.post("/comparisons", json=selection)):
        assert response.status_code == 503
        assert response.json() == {"schema_version": 1, "error": {
            "code": "service_unavailable", "request_id": response.headers["X-Request-ID"],
        }}


def test_fixture_cannot_be_served_as_live(monkeypatch):
    monkeypatch.setenv("NOUS_MODE", "live")
    with pytest.raises(ValueError, match="NOUS_MODE"):
        create_app()


def test_missing_frontend_build_preserves_fixture_api(comparison_index_dir, tmp_path):
    client = TestClient(create_app(index_dir=comparison_index_dir, frontend_dist=tmp_path))
    assert client.get("/").status_code == 503
    assert client.get("/healthz").status_code == 200
    assert client.get("/papers").json()["mode"] == "fixture"


@pytest.mark.parametrize(("updates", "code"), [
    ({"query": "  "}, "invalid_request"),
    ({"query": "a" * 1025}, "invalid_request"),
    ({"document_ids": []}, "invalid_request"),
    ({"document_ids": ["d"] * 101}, "invalid_request"),
    ({"bundle_id": "../papers"}, "invalid_request"),
    ({"bundle_id": "unknown"}, "unknown_bundle"),
    ({"k": True}, "invalid_request"),
    ({"k": 51}, "invalid_request"),
    ({"context_bytes": 12}, "invalid_request"),
    ({"context_bytes": 32769}, "invalid_request"),
    ({"context_bytes": "3200"}, "invalid_request"),
    ({"mode": "hybrid"}, "unsupported_backend"),
    ({"dense_backend": "qdrant"}, "unsupported_backend"),
    ({"path": "/tmp/secret"}, "invalid_request"),
])
def test_invalid_search_configuration(updates, code):
    from backend.search import create_app as search_app

    with TestClient(search_app({})) as client:
        response = client.post("/search", json={"query": "test", "bundle_id": "test", **updates},
                               headers={"X-Request-ID": "caller"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["request_id"] == response.headers["X-Request-ID"] != "caller"
    assert error["code"] == code
    assert "/tmp/secret" not in response.text
