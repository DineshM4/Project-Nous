"""No test requires a live API key or outbound connection."""

import json
from types import SimpleNamespace

import pytest
from tests.synthetic import local_client

from backend import answers
from backend.app import create_app


@pytest.fixture
def client(lexical_bundle, toy_counter, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with local_client(create_app({"fixture": lexical_bundle})) as api:
        yield api


QUERY = dict(bundle_alias="fixture", query="retrieval timing", k=5)


def test_opt_in_and_no_call_cases(client, monkeypatch):
    monkeypatch.setattr(answers, "_request", lambda *args: pytest.fail("unexpected call"))
    assert client.post("/search", json=QUERY).json()["answer"] is None
    request = dict(QUERY, generate=True)
    assert client.post("/search", json=request).json()["answer"]["status"] == "missing_key"
    monkeypatch.setenv("GEMINI_API_KEY", "never-sent")
    assert client.post("/search", json=dict(request, context_tokens=10)).json()["answer"]["status"] == "no_evidence"
    assert client.post("/search", json=dict(request, generate=1)).status_code == 422
    assert client.post("/search", json=dict(request, evidence=[])).status_code == 422
    assert client.post("/search", json=dict(request, expected_bundle_id="a" * 64)).status_code == 409
    assert client.post("/search", json=request, headers={"origin": "https://other.invalid"}).status_code == 403
    monkeypatch.setattr(answers, "REQUEST_LIMIT", 100)
    assert client.post("/search", json=request).json()["answer"]["status"] == "limit"


@pytest.mark.parametrize("case", [
    "supported", "partial", "insufficient", "timeout", "quota", "provider_error", "malformed",
    "candidate", "prior", "mixed", "missing", "extra", "contradiction", "empty", "usage", "unavailable",
])
def test_one_shot_citations(client, monkeypatch, case, caplog):
    calls = []
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-secret")
    baseline = client.post("/search", json=QUERY).json()

    async def fake(key, prompt):
        calls.append(json.loads(prompt))
        if case == "timeout":
            raise TimeoutError
        if case == "unavailable":
            raise ImportError
        if case in ("quota", "provider_error"):
            failure = RuntimeError(key + prompt)
            failure.code = 429 if case == "quota" else 500
            raise failure
        good = calls[0]["evidence"]["blocks"][0]["id"]
        claim = dict(text="Read the source.", evidence_ids=[good])
        status = case if case in ("partial", "insufficient") else "supported"
        payload = dict(status=status, claims=[claim])
        if case in ("insufficient", "empty"):
            payload["claims"] = []
        if case == "candidate":
            claim["evidence_ids"] = [baseline["results"][0]["passage_id"]]
        if case == "prior":
            claim["evidence_ids"] = ["b" * 64]
        if case == "mixed":
            payload["claims"].append(dict(text="Invalid", evidence_ids=[good, "unknown"]))
        if case == "missing":
            del claim["evidence_ids"]
        if case == "extra":
            claim["url"] = "https://invalid.example"
        if case == "contradiction":
            payload["status"] = "insufficient"
        part = SimpleNamespace(text="{" if case == "malformed" else json.dumps(payload), thought=False)
        candidate = SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(parts=[part]))
        usage = SimpleNamespace(total_token_count=99999 if case == "usage" else 120,
                                prompt_token_count=100, candidates_token_count=20)
        return SimpleNamespace(candidates=[candidate], usage_metadata=usage)

    monkeypatch.setattr(answers, "_request", fake)
    run = client.post("/search", json=dict(QUERY, generate=True, expected_bundle_id=baseline["bundle_id"])).json()
    assert calls == [dict(question=QUERY["query"], evidence=json.loads(run["context"]["serialized"]))]
    assert run["request_id"] != baseline["request_id"] and run["context"] == baseline["context"]
    assert run["results"] == baseline["results"]
    expected = {"candidate": "invalid_citation", "prior": "invalid_citation", "mixed": "invalid_citation",
                "missing": "malformed", "extra": "malformed", "empty": "malformed",
                "contradiction": "malformed", "usage": "limit"}.get(case, case)
    assert run["answer"]["status"] == expected
    assert bool(run["answer"]["claims"]) == (case in ("supported", "partial"))
    assert "not-a-real-secret" not in caplog.text + json.dumps(run)
    assert baseline["results"][0]["text"] not in caplog.text


@pytest.mark.parametrize("status", [200, 429, 503, "CONTINUATION"])
@pytest.mark.optional
def test_sdk_transport_never_retries(client, monkeypatch, status):
    pytest.importorskip("google.genai")
    import httpx

    calls = []
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    async def send(self, request, **kwargs):
        calls.append(request)
        if status in (429, 503):
            return httpx.Response(status, json={"error": {"code": status}}, request=request)
        text = json.dumps(dict(status="insufficient", claims=[]))
        result = {"candidates": [{"content": {"parts": [{"text": text}], "role": "model"},
                                  "finishReason": "STOP" if status == 200 else "CONTINUATION"}]}
        if status == "CONTINUATION":
            result["continuationToken"] = "unused"
        return httpx.Response(200, json=result, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    run = client.post("/search", json=dict(QUERY, generate=True)).json()
    assert len(calls) == 1
    body = json.loads(calls[0].content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "tools" not in body and "fake-test-key" not in json.dumps(body)
    assert run["answer"]["status"] == {200: "insufficient", 429: "quota"}.get(status, "provider_error")
