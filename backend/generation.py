"""One structured Gemini generation attempt with an explicit HTTP timeout."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from json import JSONDecodeError
from typing import TYPE_CHECKING, Literal

from pydantic import ValidationError

from .context import OUTPUT_LIMIT, check_request

if TYPE_CHECKING:
    import httpx2
    from google.genai import types


MODEL = "gemini-3.5-flash-lite"
TIMEOUT_MS = 30_000
ENDPOINT = "https://generativelanguage.googleapis.com"
REFUSALS = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MODEL_ARMOR"}
FailureCode = Literal["provider_timeout", "provider_refusal", "rate_limited", "provider_failure",
                      "invalid_model_output", "invalid_request"]


@dataclass(frozen=True)
class GenerationRequest:
    system_instruction: str
    context: str
    schema: dict


@dataclass(frozen=True)
class GenerationReply:
    text: str
    usage: dict[str, int]


class GenerationFailure(Exception):
    def __init__(self, code: FailureCode, usage: dict[str, int] | None = None, *, detail: str | None = None):
        super().__init__(code)
        self.code = code
        self.usage = usage or {}
        self.detail = detail


GenerationProvider = Callable[[GenerationRequest], GenerationReply]


def _check_wire_request(request: httpx2.Request) -> None:
    # The SDK owns the final JSON encoding. Check its actual bytes before transport.
    if request.method != "POST" or str(request.url) != f"{ENDPOINT}/v1beta/models/{MODEL}:generateContent":
        raise GenerationFailure("provider_failure", detail="unexpected_endpoint")
    try:
        check_request(request.content.decode("utf-8"), OUTPUT_LIMIT)
    except ValueError:
        raise GenerationFailure("invalid_request", detail="wire_budget") from None


def _read_reply(response: types.GenerateContentResponse) -> GenerationReply:
    meta = response.usage_metadata
    usage = {}
    if meta is not None:
        usage = meta.model_dump(
            include={"prompt_token_count", "candidates_token_count", "thoughts_token_count",
                     "total_token_count", "cached_content_token_count"},
            exclude_none=True,
        )
    if response.prompt_feedback and response.prompt_feedback.block_reason not in (None, "BLOCKED_REASON_UNSPECIFIED"):
        raise GenerationFailure("provider_refusal", usage, detail="prompt_blocked")
    candidates = response.candidates or []
    if len(candidates) != 1:
        raise GenerationFailure("invalid_model_output", usage, detail="candidate_count")
    candidate = candidates[0]
    if candidate.finish_reason in REFUSALS:
        raise GenerationFailure("provider_refusal", usage, detail="finish_refused")
    if candidate.finish_reason != "STOP":
        detail = "max_tokens" if candidate.finish_reason == "MAX_TOKENS" else "incomplete_finish"
        raise GenerationFailure("invalid_model_output", usage, detail=detail)
    if not candidate.content:
        raise GenerationFailure("invalid_model_output", usage, detail="empty_content")
    parts = candidate.content.parts or []
    text_fields = {"text", "thought", "thought_signature", "part_metadata"}
    if any(part.model_dump(exclude=text_fields, exclude_none=True) for part in parts):
        raise GenerationFailure("invalid_model_output", usage, detail="unexpected_part")
    parts = [part for part in parts if not part.thought]
    if not parts or any(part.text is None for part in parts):
        raise GenerationFailure("invalid_model_output", usage, detail="missing_text")
    return GenerationReply("".join(part.text for part in parts), usage)


@contextmanager
def gemini_provider(api_key: str, *, transport: httpx2.BaseTransport | None = None) -> Iterator[GenerationProvider]:
    if not api_key.strip():
        raise ValueError("an explicit Gemini credential is required")
    import httpx2
    from google import genai
    from google.genai import errors, types

    with httpx2.Client(transport=transport, trust_env=False, follow_redirects=False, timeout=TIMEOUT_MS / 1000,
                       event_hooks={"request": [_check_wire_request]}) as http:
        options = types.HttpOptions(base_url=ENDPOINT, api_version="v1beta", timeout=TIMEOUT_MS,
                                    retry_options=types.HttpRetryOptions(attempts=1), httpx_client=http)
        with genai.Client(api_key=api_key, vertexai=False, enterprise=False, http_options=options) as client:
            def generate(request: GenerationRequest) -> GenerationReply:
                config = types.GenerateContentConfig(
                    system_instruction=request.system_instruction, response_mime_type="application/json",
                    response_json_schema=request.schema, max_output_tokens=OUTPUT_LIMIT,
                    automatic_continuation=False,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                )
                try:
                    response = client.models.generate_content(model=MODEL, contents=request.context, config=config)
                except (httpx2.TimeoutException, TimeoutError):
                    raise GenerationFailure("provider_timeout", detail="transport_timeout") from None
                except errors.APIError as error:
                    detail = f"http_{error.code}" if type(error.code) is int else "http_error"
                    if error.code in (408, 504):
                        raise GenerationFailure("provider_timeout", detail=detail) from None
                    if error.code == 429:
                        raise GenerationFailure("rate_limited", detail=detail) from None
                    raise GenerationFailure("provider_failure", detail=detail) from None
                except httpx2.RequestError:
                    raise GenerationFailure("provider_failure", detail="transport_error") from None
                except (JSONDecodeError, ValidationError, TypeError):
                    # The upstream body can be malformed JSON or fail SDK response validation.
                    raise GenerationFailure("invalid_model_output", detail="malformed_provider_response") from None
                return _read_reply(response)
            yield generate
