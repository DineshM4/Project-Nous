import json
import logging
from pathlib import Path

import httpx2
import pytest

from backend import comparison, context, generation
from backend.schemas import ComparisonInput, ErrorEnvelope


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/comparisons"
KEY = "synthetic-credential-for-mock-transport"


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_bytes())


@pytest.fixture
def selection():
    return ComparisonInput(paper_version_ids=fixture("complete")["paper_version_ids"])


def response_body(output, finish="STOP"):
    return {"candidates": [{"finishReason": finish, "content": {"role": "model", "parts": [{"text": output}]}}],
            "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 67, "totalTokenCount": 267}}


def run_mock(index, selection, handler):
    with generation.gemini_provider(KEY, transport=httpx2.MockTransport(handler)) as provider:
        return comparison.compare(index, selection, provider=provider, request_id="test-request")


@pytest.mark.parametrize("name", ["complete", "abstention"])
def test_service_sends_one_bounded_request_and_resolves_fixture(comparison_index, selection, name, caplog):
    expected = fixture(name)
    output = json.dumps({k: expected[k] for k in ("cells", "synthesis")})
    requests = []

    def handler(request):
        requests.append(request)
        return httpx2.Response(200, json=response_body(output))

    caplog.set_level(logging.INFO, logger=comparison.__name__)
    result = run_mock(comparison_index, selection, handler)
    assert result.model_dump(mode="json") == expected
    request, = requests
    assert str(request.url) == f"{generation.ENDPOINT}/v1beta/models/{generation.MODEL}:generateContent"
    assert request.headers["x-goog-api-key"] == KEY and KEY.encode() not in request.content
    assert request.extensions["timeout"]["read"] == generation.TIMEOUT_MS / 1000
    wire = json.loads(request.content)
    assert wire["systemInstruction"]["parts"][0]["text"] == comparison.INSTRUCTIONS
    assert wire["contents"][0]["parts"][0]["text"] == context.assemble(comparison_index, selection.paper_version_ids)["context"]
    assert set(wire) == {"contents", "generationConfig", "systemInstruction"}
    assert wire["generationConfig"] == {"maxOutputTokens": context.OUTPUT_LIMIT, "responseMimeType": "application/json",
                                        "responseJsonSchema": comparison.generation_schema()}
    assert len(request.content) + context.OUTPUT_LIMIT <= context.REQUEST_LIMIT
    assert "total_token_count" in caplog.text and "267" in caplog.text and KEY not in caplog.text
    assert expected["evidence"][0]["excerpt"] not in caplog.text


@pytest.mark.parametrize("status,body,expected", [
    (200, response_body("invalid JSON"), "invalid_model_output"),
    (200, response_body('{"cells":[]}'), "invalid_model_output"),
    (200, 123, "invalid_model_output"),
    (200, {"candidates": [42]}, "invalid_model_output"),
    (200, response_body("{}", "MAX_TOKENS"), "invalid_model_output"),
    (200, response_body("{}", "CONTINUATION"), "invalid_model_output"),
    (200, response_body("{}", "SAFETY"), "provider_refusal"),
    (200, {"promptFeedback": {"blockReason": "SAFETY"}}, "provider_refusal"),
    (403, {}, "provider_failure"), (429, {}, "rate_limited"),
    (503, {}, "provider_failure"), (504, {}, "provider_timeout"),
])
def test_provider_failures_are_one_attempt_and_one_error(comparison_index, selection, status, body, expected):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx2.Response(status, json=body if status == 200 else {"error": {"code": status, "message": KEY}})

    result = run_mock(comparison_index, selection, handler)
    assert len(calls) == 1
    assert result.model_dump(mode="json") == {"schema_version": 1, "error": {"code": expected, "request_id": "test-request"}}


@pytest.mark.parametrize("error,code", [(httpx2.ReadTimeout, "provider_timeout"), (httpx2.ConnectError, "provider_failure")])
def test_transport_failure_has_no_retry(comparison_index, selection, error, code):
    calls = []
    def handler(request):
        calls.append(request)
        raise error(KEY, request=request)
    result = run_mock(comparison_index, selection, handler)
    assert len(calls) == 1 and isinstance(result, ErrorEnvelope)
    assert result.error.code == code and KEY not in result.model_dump_json()


def test_unknown_paper_never_calls_provider(comparison_index):
    selection = ComparisonInput(paper_version_ids=["missing", "also-missing"])
    result = comparison.compare(comparison_index, selection, provider=lambda _: pytest.fail("unexpected call"), request_id="r")
    assert result.error.code == "invalid_request"


@pytest.mark.parametrize("oversized", ["instructions", "schema"])
def test_preflight_counts_full_input_before_provider(comparison_index, selection, monkeypatch, oversized):
    extra = "é" * (context.REQUEST_LIMIT // 2)
    if oversized == "instructions":
        monkeypatch.setattr(comparison, "INSTRUCTIONS", extra)
    else:
        monkeypatch.setattr(comparison, "generation_schema", lambda: {"description": extra})
    result = comparison.compare(comparison_index, selection, provider=lambda _: pytest.fail("unexpected call"), request_id="r")
    assert result.error.code == "invalid_request"


def test_sdk_body_cap_checked_before_transport():
    huge = generation.GenerationRequest("test", "x" * context.REQUEST_LIMIT, {})
    with generation.gemini_provider(KEY, transport=httpx2.MockTransport(lambda _: pytest.fail("over-budget request sent"))) as generate:
        with pytest.raises(generation.GenerationFailure, match="invalid_request"):
            generate(huge)


def test_unparseable_upstream_response_is_safe(comparison_index, selection):
    result = run_mock(comparison_index, selection, lambda _: httpx2.Response(200, content=b"broken JSON"))
    assert result.error.code == "invalid_model_output"


def test_text_with_an_unexpected_function_call_rejects_entire_result(comparison_index, selection):
    matrix = fixture("complete")
    body = response_body(json.dumps({k: matrix[k] for k in ("cells", "synthesis")}))
    body["candidates"][0]["content"]["parts"][0]["functionCall"] = {"name": "unexpected"}
    result = run_mock(comparison_index, selection, lambda _: httpx2.Response(200, json=body))
    assert result.model_dump(mode="json") == {
        "schema_version": 1, "error": {"code": "invalid_model_output", "request_id": "test-request"}
    }


def test_invalid_citation_preserves_reported_usage_without_repair(comparison_index, selection, caplog):
    expected = fixture("complete")
    expected["cells"][0]["evidence_ids"] = expected["cells"][-1]["evidence_ids"]
    output = json.dumps({k: expected[k] for k in ("cells", "synthesis")})
    calls = []
    def handler(request):
        calls.append(request)
        return httpx2.Response(200, json=response_body(output))
    caplog.set_level(logging.INFO, logger=comparison.__name__)
    result = run_mock(comparison_index, selection, handler)
    assert result.error.code == "invalid_model_output" and len(calls) == 1
    assert "total_token_count" in caplog.text and "267" in caplog.text


def test_provider_schema_describes_only_generated_fields():
    schema = comparison.generation_schema()
    assert set(schema["properties"]) == {"cells", "synthesis"}
    cells = schema["properties"]["cells"]["items"]
    states = [schema["$defs"][branch["$ref"].split("/")[-1]] for branch in cells["anyOf"]]
    assert {s["properties"]["status"]["enum"][0] for s in states} == {"supported", "insufficient_evidence"}
    assert all(s["additionalProperties"] is False for s in states)
    for keyword in ("discriminator", "oneOf", "const", "minLength", "pattern"):
        assert f'"{keyword}":' not in json.dumps(schema)


@pytest.mark.parametrize("size", [2, 3])
def test_wire_budget_and_canonical_citations_for_supported_sizes(comparison_index, size):
    from backend.app import fixture_provider

    papers = list(fixture("complete")["paper_version_ids"])
    if size == 3:
        papers.append(fixture("field-guide-cells")[0]["paper_version_id"])
    selection = ComparisonInput(paper_version_ids=papers)
    replay = fixture_provider("complete")
    requests = []

    def handler(request):
        requests.append(request)
        wire = json.loads(request.content)
        reserve = wire["generationConfig"]["maxOutputTokens"]
        assert reserve == context.OUTPUT_LIMIT == 3200
        assert len(request.content) + reserve <= context.REQUEST_LIMIT
        supplied = wire["contents"][0]["parts"][0]["text"]
        reply = replay(generation.GenerationRequest("", supplied, {}))
        return httpx2.Response(200, json=response_body(reply.text))

    result = run_mock(comparison_index, selection, handler)
    assert len(requests) == 1 and len(result.cells) == size * 4
    owners = {e.block_id: e.paper_version_id for e in result.evidence}
    assert all(owners[ref] == c.paper_version_id for c in result.cells
               if c.status == "supported" for ref in c.evidence_ids)


@pytest.mark.parametrize("http_status,body,detail", [
    (200, response_body("truncated", "MAX_TOKENS"), "max_tokens"),
    (200, response_body("{}", "CONTINUATION"), "incomplete_finish"),
    (200, response_body("invalid JSON"), "matrix_validation"),
    (400, {}, "http_400"), (503, {}, "http_503"),
])
def test_live_diagnostic_is_redacted_and_does_not_change_public_error(
    comparison_index, selection, caplog, http_status, body, detail
):
    calls = []
    def handler(request):
        calls.append(request)
        payload = body if http_status == 200 else {"error": {"code": http_status, "message": KEY}}
        return httpx2.Response(http_status, json=payload)

    caplog.set_level(logging.INFO, logger=comparison.__name__)
    result = run_mock(comparison_index, selection, handler)
    assert len(calls) == 1 and isinstance(result, ErrorEnvelope)
    assert set(result.error.model_dump()) == {"code", "request_id"}
    assert f"detail={detail} " in caplog.text and KEY not in caplog.text
