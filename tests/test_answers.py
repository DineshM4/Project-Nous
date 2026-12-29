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
    assert calls[0].headers["X-Server-Timeout"] == str(answers.DEADLINE)
    body = json.loads(calls[0].content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "tools" not in body and "fake-test-key" not in json.dumps(body)
    assert run["answer"]["status"] == {200: "insufficient", 429: "quota"}.get(status, "provider_error")


def completion(text, finish="STOP"):
    part = SimpleNamespace(text=text, thought=False)
    candidate = SimpleNamespace(finish_reason=finish, content=SimpleNamespace(parts=[part]))
    return SimpleNamespace(candidates=[candidate], usage_metadata=None)


def test_signed_rewrite_and_grounded_answer(client, monkeypatch):
    calls = []

    async def fake(key, prompt, **options):
        calls.append(json.loads(prompt))
        if len(calls) == 1:
            assert options["deadline"] == 3 and options["output_limit"] <= 256
            return completion('{"query":"inference time"}')
        return completion('{"status":"insufficient","claims":[]}')

    monkeypatch.setattr(answers, "_request", fake)
    monkeypatch.setenv("GEMINI_API_KEY", "never-sent")
    body = dict(QUERY, query="  retrieval timing  ", document_ids=["synthetic-alpha-v1"])
    baseline = client.post("/search", json=dict(body, query="inference time")).json()
    assert baseline["rewrite"]["status"] == "disabled"
    for invalid in (dict(rewrite=1), dict(component_depth=2), dict(document_ids=["bad"]),
                    dict(generate=True), dict(query="x" * 1025)):
        assert client.post("/search", json={**body, "rewrite": True, **invalid}).status_code == 422
    assert not calls
    run = client.post("/search", json=dict(body, rewrite=True)).json()
    meta = run["rewrite"]
    assert meta["requested"] and meta["applied"] and meta["effective_query"] == "inference time"
    assert meta["latency_ms"] > 0 and "rewrite" not in run["timings_ms"]
    assert sum(run["timings_ms"].values()) <= run["retrieval_ms"]
    assert run["config"]["query"] == QUERY["query"] and run["config"]["document_ids"] == body["document_ids"]
    assert run["results"] == baseline["results"] and run["context"] == baseline["context"]
    request = dict(run["config"], generate=True, reuse=meta, expected_bundle_id=run["bundle_id"])
    for invalid in (dict(k=3), dict(query="other"), dict(document_ids=None), dict(rewrite=False),
                    dict(reuse=dict(meta, effective_query="forged")), dict(reuse=dict(meta, latency_ms=0))):
        assert client.post("/search", json={**request, **invalid}).status_code == 422
    assert client.post("/search", json=dict(request, expected_bundle_id="0" * 64)).status_code == 409
    assert calls == [{"question": QUERY["query"]}]
    answered = client.post("/search", json=request).json()
    assert answered["rewrite"] == meta and answered["context"] == baseline["context"]
    assert calls[1:] == [dict(question=QUERY["query"], evidence=json.loads(baseline["context"]["serialized"]))]


@pytest.mark.parametrize("value,reason", [
    (None, "missing_key"), (TimeoutError(), "timeout"), (ImportError(), "unavailable"),
    (ConnectionError("secret"), "provider_error"), (429, "quota"), ("{", "malformed"),
    ('{"query":"   "}', "malformed"), ('{"query":"test","extra":1}', "malformed"),
    ('{"query":"one","query":"two"}', "malformed"), ('{"query":"Answer: text"}', "malformed"),
    ('{"query":"How to"}', "malformed"), (json.dumps(dict(query="x" * 1025)), "malformed"),
    ('{"query":"not retrieval timing"}', "malformed"), ('{"query":"retrieval in 2026"}', "malformed"),
    ("MAX_TOKENS", "limit"), (json.dumps(dict(query=QUERY["query"])), None),
])
def test_rewrite_fallback_and_noop(client, monkeypatch, value, reason):
    async def fake(key, prompt, **options):
        if isinstance(value, Exception):
            raise value
        if value == 429:
            error = RuntimeError(key)
            error.code = 429
            raise error
        return completion(value, "MAX_TOKENS" if value == "MAX_TOKENS" else "STOP")

    if value is not None:
        monkeypatch.setenv("GEMINI_API_KEY", "secret")
    monkeypatch.setattr(answers, "_request", fake)
    run = client.post("/search", json=dict(QUERY, rewrite=True)).json()
    meta = run["rewrite"]
    assert meta["status"] == ("fallback" if reason else "unchanged") and meta["reason"] == reason
    assert meta["effective_query"] == QUERY["query"] and not meta["applied"] and "secret" not in json.dumps(meta)
    assert run["results"] == client.post("/search", json=QUERY).json()["results"]


@pytest.mark.parametrize("failure", ["input_too_long", "pair_too_long"])
def test_length_retries_only_changed_query_once(client, monkeypatch, failure):
    from backend import dense, reranker, search_service
    from unittest.mock import AsyncMock, Mock

    exc = dense.InputTooLong if failure == "input_too_long" else reranker.PairTooLong
    original = search_service.search_with_context

    def limited(index, query, **kw):
        if query != QUERY["query"]:
            raise exc
        return original(index, query, **kw)

    rank = Mock(side_effect=limited)
    provider = AsyncMock(return_value=completion('{"query":"longer query"}'))
    monkeypatch.setattr(search_service, "search_with_context", rank)
    monkeypatch.setattr(answers, "_request", provider)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    run = client.post("/search", json=dict(QUERY, rewrite=True)).json()
    assert [c.args[1] for c in rank.call_args_list] == ["longer query", QUERY["query"]]
    assert run["rewrite"]["reason"] == failure and not run["rewrite"]["applied"]
    provider.assert_awaited_once()
    rank.side_effect = exc
    assert client.post("/search", json=dict(QUERY, rewrite=True)).json()["error"]["code"] == failure
    assert rank.call_count == 4


@pytest.mark.optional
def test_sdk_rewrite_once(client, monkeypatch):
    pytest.importorskip("google.genai")
    import httpx

    calls = []

    async def send(self, request, **kwargs):
        calls.append(request)
        return httpx.Response(429, json={"error": {"code": 429}}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    run = client.post("/search", json=dict(QUERY, rewrite=True)).json()
    request, = calls
    assert request.headers.get_list("X-Server-Timeout") == ["10"]
    assert request.extensions["timeout"] == dict(connect=3, read=3, write=3, pool=3)
    body = json.loads(request.content)
    assert json.loads(body["contents"][0]["parts"][0]["text"]) == {"question": QUERY["query"]}
    assert body["generationConfig"]["temperature"] == 0 and "tools" not in body
    assert run["rewrite"]["reason"] == "quota"
