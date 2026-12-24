"""Gemini LlmClient adapter tests (MockTransport, recorded Gemini envelope)."""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from match_engine.adapters.llm.gemini import (
    DEFAULT_GEMINI_MODEL,
    GeminiLlmClient,
)
from match_engine.application.errors import LlmRequestError

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SUCCESS_ENVELOPE = json.loads(
    (FIXTURES / "llm" / "gemini_success.json").read_text(encoding="utf-8")
)
SCHEMA = {
    "type": "object",
    "properties": {
        "home_score": {"type": "integer"},
        "away_score": {"type": "integer"},
        "reasoning": {"type": "string"},
    },
    "required": ["home_score", "away_score", "reasoning"],
}
SECRET = "test-secret-key-do-not-log"


def _client(handler: object, **overrides: object) -> GeminiLlmClient:
    options: dict[str, object] = {
        "api_key": SECRET,
        "model": "gemini-2.5-flash",
        "base_url": "https://gemini.example.test/v1beta",
        "client": httpx.Client(transport=httpx.MockTransport(handler)),  # type: ignore[arg-type]
        "sleep": lambda _: None,
        "random_uniform": lambda low, high: high,
    }
    options.update(overrides)
    return GeminiLlmClient(**options)  # type: ignore[arg-type]


def test_default_model_is_pinned() -> None:
    assert DEFAULT_GEMINI_MODEL == "gemini-2.5-flash"


def test_generate_json_sends_structured_output_request_and_parses_text() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=SUCCESS_ENVELOPE)

    client = _client(handler, api_key=SecretStr(SECRET))

    completion = client.generate_json(
        system_prompt="system rules",
        user_prompt="fixture prompt",
        schema=SCHEMA,
        schema_name="context_signal",
    )

    assert completion.provider == "gemini"
    assert completion.model == "gemini-2.5-flash-recorded"
    parsed = json.loads(completion.text)
    assert parsed == {
        "home_score": 1,
        "away_score": 0,
        "reasoning": (
            "The home side has a key forward back in training while the visitors "
            "report no fresh availability boost."
        ),
    }

    assert len(captured) == 1
    request = captured[0]
    assert str(request.url) == (
        "https://gemini.example.test/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert SECRET not in str(request.url)
    assert request.headers["x-goog-api-key"] == SECRET
    body = json.loads(request.content)
    assert body["systemInstruction"] == {"parts": [{"text": "system rules"}]}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "fixture prompt"}]}]
    config = body["generationConfig"]
    assert config["temperature"] == 0.0
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == SCHEMA
    assert config["maxOutputTokens"] == 512


def test_transient_statuses_retry_then_succeed() -> None:
    responses = iter(
        [
            httpx.Response(503),
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, json=SUCCESS_ENVELOPE),
        ]
    )
    waits: list[float] = []
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return next(responses)

    client = _client(handler, max_retries=3, sleep=waits.append)

    completion = client.generate_json(
        system_prompt="s", user_prompt="u", schema=SCHEMA, schema_name="context_signal"
    )

    assert completion.provider == "gemini"
    assert len(calls) == 3
    assert waits == [1.0, 0.0]


def test_transport_errors_retry_with_exponential_caps() -> None:
    attempts = {"count": 0}
    uniform_calls: list[tuple[float, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] < 4:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=SUCCESS_ENVELOPE)

    def fake_uniform(low: float, high: float) -> float:
        uniform_calls.append((low, high))
        return low

    client = _client(handler, max_retries=4, random_uniform=fake_uniform)

    client.generate_json(
        system_prompt="s", user_prompt="u", schema=SCHEMA, schema_name="context_signal"
    )

    assert attempts["count"] == 4
    assert uniform_calls == [(0.0, 1.0), (0.0, 2.0), (0.0, 4.0)]


def test_retry_after_is_capped_at_sixty_seconds() -> None:
    responses = iter([httpx.Response(429, headers={"Retry-After": "120"}), httpx.Response(500)])
    waits: list[float] = []
    client = _client(
        lambda request: next(responses),
        max_retries=2,
        sleep=waits.append,
    )

    with pytest.raises(LlmRequestError, match="after 2 attempts"):
        client.generate_json(
            system_prompt="s", user_prompt="u", schema=SCHEMA, schema_name="context_signal"
        )

    assert waits == [60.0]


def test_non_retryable_client_error_fails_fast_without_leaking_key() -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(
            400,
            json={"error": {"message": "API key not valid. Please pass a valid API key."}},
        )

    client = _client(handler, max_retries=3)

    with pytest.raises(LlmRequestError) as exc_info:
        client.generate_json(
            system_prompt="s", user_prompt="u", schema=SCHEMA, schema_name="context_signal"
        )

    assert calls["count"] == 1
    message = str(exc_info.value)
    assert "HTTP 400" in message
    assert "API key not valid" in message
    assert SECRET not in message


def test_exhausted_retries_raise_request_error() -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(503)

    client = _client(handler, max_retries=3)

    with pytest.raises(LlmRequestError, match="failed after 3 attempts: HTTP 503"):
        client.generate_json(
            system_prompt="s", user_prompt="u", schema=SCHEMA, schema_name="context_signal"
        )

    assert calls["count"] == 3


def test_non_json_http_body_raises_request_error() -> None:
    client = _client(lambda request: httpx.Response(200, text="<html>oops</html>"))

    with pytest.raises(LlmRequestError, match="non-JSON HTTP body"):
        client.generate_json(
            system_prompt="s", user_prompt="u", schema=SCHEMA, schema_name="context_signal"
        )


def test_error_envelope_in_200_raises_request_error() -> None:
    client = _client(
        lambda request: httpx.Response(
            200, json={"error": {"message": "quota exceeded for project"}}
        )
    )

    with pytest.raises(LlmRequestError, match="quota exceeded"):
        client.generate_json(
            system_prompt="s", user_prompt="u", schema=SCHEMA, schema_name="context_signal"
        )


def test_blocked_prompt_feedback_raises_request_error() -> None:
    client = _client(
        lambda request: httpx.Response(
            200, json={"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []}
        )
    )

    with pytest.raises(LlmRequestError, match="blocked: SAFETY"):
        client.generate_json(
            system_prompt="s", user_prompt="u", schema=SCHEMA, schema_name="context_signal"
        )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "no candidates"),
        ({"candidates": []}, "no candidates"),
        ({"candidates": ["bad"]}, "candidate is malformed"),
        ({"candidates": [{"content": {}}]}, "no content parts"),
        (
            {"candidates": [{"content": {"parts": [{"text": "   "}]}}]},
            "contained no text",
        ),
    ],
)
def test_malformed_envelopes_raise_request_error(payload: dict[str, object], message: str) -> None:
    client = _client(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(LlmRequestError, match=message):
        client.generate_json(
            system_prompt="s", user_prompt="u", schema=SCHEMA, schema_name="context_signal"
        )


def test_model_falls_back_to_configured_name_when_version_missing() -> None:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": '{"home_score": 0, "away_score": 0, "reasoning": "x"}'}]
                }
            }
        ]
    }
    client = _client(
        lambda request: httpx.Response(200, json=payload),
        model="gemini-custom",
    )

    completion = client.generate_json(
        system_prompt="s", user_prompt="u", schema=SCHEMA, schema_name="context_signal"
    )

    assert completion.model == "gemini-custom"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_key": " "},
        {"model": ""},
        {"max_retries": 0},
        {"timeout_seconds": 0},
        {"backoff_base_seconds": 0},
    ],
)
def test_constructor_validates_configuration(tmp_path: Path, kwargs: dict[str, object]) -> None:
    options: dict[str, object] = {"api_key": "key"}
    options.update(kwargs)
    with pytest.raises(ValueError):
        GeminiLlmClient(**options)  # type: ignore[arg-type]
