"""Gemini ``LlmClient`` adapter using the REST generateContent endpoint.

The API key travels only in the ``x-goog-api-key`` header and is never logged
or placed in a URL. Transient transport/429/5xx failures retry with exponential
backoff plus full jitter; other 4xx fail fast. Structured outputs are requested
with ``responseMimeType=application/json`` and our JSON schema.
"""

import random
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx
from pydantic import SecretStr

from match_engine.application.dtos import LlmCompletion
from match_engine.application.errors import LlmRequestError
from match_engine.logging_setup import get_logger

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
USER_AGENT = "match-engine/0.1 (learning project; Gemini structured-output client)"
MAX_BACKOFF_SECONDS = 60.0


class GeminiLlmClient:
    """Structured-JSON generation through Gemini's REST API."""

    provider = "gemini"

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        model: str = DEFAULT_GEMINI_MODEL,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        random_uniform: Callable[[float, float], float] = random.uniform,
    ) -> None:
        key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        if not key.strip():
            raise ValueError("Gemini API key must not be empty")
        if not model.strip():
            raise ValueError("Gemini model name must not be empty")
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if backoff_base_seconds <= 0:
            raise ValueError("backoff_base_seconds must be positive")
        self._api_key = key.strip()
        self._model = model.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._client = client
        self._sleep = sleep
        self._random_uniform = random_uniform
        self._logger = get_logger(__name__)

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: Mapping[str, object],
        schema_name: str,
    ) -> LlmCompletion:
        url = f"{self._base_url}/models/{self._model}:generateContent"
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self._temperature,
                "maxOutputTokens": self._max_output_tokens,
                "responseMimeType": "application/json",
                "responseJsonSchema": dict(schema),
            },
        }
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload = self._post_with_retries(url, body, headers)
        return self._parse_response(payload, fallback_model=self._model, schema_name=schema_name)

    def _post_with_retries(
        self,
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        if self._client is not None:
            return self._post_loop(self._client, url, body, headers)
        timeout = httpx.Timeout(self._timeout_seconds)
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            return self._post_loop(client, url, body, headers)

    def _post_loop(
        self,
        client: httpx.Client,
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        last_error = "unknown error"
        for attempt in range(1, self._max_retries + 1):
            retry_after: float | None = None
            try:
                response = client.post(url, json=body, headers=headers)
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                status = response.status_code
                if status == 200:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        raise LlmRequestError("LLM provider returned non-JSON HTTP body") from exc
                    if not isinstance(payload, dict):
                        raise LlmRequestError("LLM provider returned an unexpected JSON envelope")
                    return payload
                if status != 429 and not 500 <= status < 600:
                    message = _provider_error_message(response)
                    suffix = f": {message}" if message else ""
                    raise LlmRequestError(f"LLM provider returned HTTP {status}{suffix}")
                last_error = f"HTTP {status}"
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))

            if attempt >= self._max_retries:
                break
            delay = self._retry_delay(attempt, retry_after)
            self._logger.warning(
                "llm_provider_retry",
                provider=self.provider,
                attempt=attempt,
                max_attempts=self._max_retries,
                error=last_error,
                wait_seconds=round(delay, 3),
            )
            self._sleep(delay)

        raise LlmRequestError(
            f"LLM request failed after {self._max_retries} attempts: {last_error}"
        )

    def _retry_delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, MAX_BACKOFF_SECONDS)
        cap = min(
            MAX_BACKOFF_SECONDS,
            self._backoff_base_seconds * (2 ** (attempt - 1)),
        )
        return self._random_uniform(0.0, cap)

    def _parse_response(
        self,
        payload: dict[str, Any],
        *,
        fallback_model: str,
        schema_name: str,
    ) -> LlmCompletion:
        error = payload.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or "provider error")
            raise LlmRequestError(f"LLM provider error: {message[:300]}")
        feedback = payload.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise LlmRequestError(f"LLM prompt blocked: {str(feedback.get('blockReason'))[:120]}")
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LlmRequestError(f"LLM response has no candidates for schema {schema_name}")
        first = candidates[0]
        if not isinstance(first, dict):
            raise LlmRequestError("LLM response candidate is malformed")
        content = first.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            raise LlmRequestError("LLM response has no content parts")
        texts = [
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        text = "".join(texts).strip()
        if not text:
            raise LlmRequestError("LLM response contained no text")
        model = str(payload.get("modelVersion") or fallback_model)
        return LlmCompletion(text=text, provider=self.provider, model=model)


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def _provider_error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return ""
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or "")[:300]
    return ""
