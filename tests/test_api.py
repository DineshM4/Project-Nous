import pytest
from tests.synthetic import local_client

from backend.app import create_app


def test_search_and_collection_operations():
    paths = create_app().openapi()["paths"]
    assert {(method, path) for path, ops in paths.items() for method in ops} == {
        ("get", "/collections"), ("post", "/collections"), ("get", "/collections/{key}"),
        ("post", "/collections/{key}/documents"), ("get", "/collections/{key}/documents/{document}"),
        ("post", "/collections/{key}/build"), ("post", "/collections/{key}/projection"),
        ("delete", "/collections/{key}/documents/{document}"), ("delete", "/collections/{key}"),
        ("get", "/collections/{key}/documents/{document}/source"),
        ("get", "/search/catalog"), ("get", "/search/healthz"), ("post", "/search"),
    }


def test_request_alias_and_snapshot_digest_are_distinct(lexical_bundle):
    with local_client(create_app({"fixture": lexical_bundle})) as client:
        entry, = client.get("/search/catalog").json()
        assert entry["bundle_alias"] == "fixture" and len(entry["bundle_id"]) == 64
        assert (entry["document_count"], entry["passage_count"]) == (3, 20)
        assert client.get("/search/healthz?bundle_id=fixture").status_code == 422
        assert client.post("/search", json={"bundle_id": "fixture", "query": "time"}).status_code == 422
        run = client.post("/search", json={"bundle_alias": "fixture", "query": "time"}).json()
        assert run["config"]["bundle_alias"] == "fixture" and "bundle_id" not in run["config"]
        assert run["bundle_id"] == entry["bundle_id"]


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
    ({"context_bytes": 3200}, "invalid_request"),
    ({"expansion": "recursive"}, "invalid_request"),
    ({"mmr_lambda": True}, "invalid_request"),
    ({"mmr_lambda": 1.1}, "invalid_request"),
    ({"context_tokens": "3200"}, "invalid_request"),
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
