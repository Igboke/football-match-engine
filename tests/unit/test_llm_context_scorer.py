"""Scorer, schema, prompt, fallback, and null scorer tests (offline)."""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from match_engine.adapters.llm.fallback import FallbackContextScorer
from match_engine.adapters.llm.null import NullContextScorer
from match_engine.adapters.llm.prompt import SYSTEM_PROMPT, build_user_prompt
from match_engine.adapters.llm.schema import ContextSignalPayload, context_output_schema
from match_engine.adapters.llm.scorer import RETRY_SUFFIX, LlmContextScorer
from match_engine.application.dtos import FixtureNews, LlmCompletion
from match_engine.application.errors import (
    InvalidContextResponseError,
    LlmRequestError,
)
from match_engine.domain.models import Fixture, NewsItem

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "llm"
NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
FIXTURE = Fixture(
    fixture_date=date(2026, 12, 26),
    league_code="E0",
    home_team="Arsenal",
    away_team="Chelsea",
)
HOME_NEWS = (
    NewsItem(
        title="Arsenal striker returns to full training",
        url="https://news.example.test/a",
        source="Example Sports",
        published_at=datetime(2026, 12, 21, 10, 0, tzinfo=UTC),
        summary="The forward has recovered from a minor knock.",
    ),
)
NEWS = FixtureNews(home_items=HOME_NEWS, away_items=())


def _fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class FixedClock:
    def now(self) -> datetime:
        return NOW


class ScriptedLlm:
    def __init__(self, outcomes: Sequence[LlmCompletion | Exception]) -> None:
        self._outcomes = iter(outcomes)
        self.calls: list[dict[str, object]] = []

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: Mapping[str, object],
        schema_name: str,
    ) -> LlmCompletion:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema": schema,
                "schema_name": schema_name,
            }
        )
        outcome = next(self._outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _completion(text: str, *, provider: str = "gemini", model: str = "gemini-x") -> LlmCompletion:
    return LlmCompletion(text=text, provider=provider, model=model)


def test_payload_schema_is_precise_and_forbids_extras() -> None:
    schema = context_output_schema()
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"home_score", "away_score", "reasoning"}
    assert schema["properties"]["home_score"]["minimum"] == -3
    assert schema["properties"]["home_score"]["maximum"] == 3
    assert schema["properties"]["away_score"]["minimum"] == -3
    assert schema["properties"]["away_score"]["maximum"] == 3
    assert schema["properties"]["reasoning"]["maxLength"] == 280


@pytest.mark.parametrize(
    "text",
    [
        _fixture_text("context_no_news.json"),
        _fixture_text("context_foreign_language.json"),
        _fixture_text("context_contradictory.json"),
    ],
)
def test_recorded_edge_case_responses_are_schema_valid(text: str) -> None:
    payload = ContextSignalPayload.model_validate_json(text)
    assert -3 <= payload.home_score <= 3
    assert -3 <= payload.away_score <= 3
    assert payload.reasoning


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (_fixture_text("context_invalid.txt"), "Invalid JSON"),
        (_fixture_text("context_out_of_range.json"), "less than or equal to 3"),
        (_fixture_text("context_extra_key.json"), "Extra inputs are not permitted"),
        ('{"home_score": true, "away_score": 0, "reasoning": "x"}', "valid integer"),
        ('{"home_score": 1.0, "away_score": 0, "reasoning": "x"}', "valid integer"),
        ('{"home_score": 0, "away_score": 0, "reasoning": "   "}', "reasoning"),
        ('{"home_score": 0, "away_score": 0, "reasoning": "' + "x" * 281 + '"}', "at most 280"),
        ('{"home_score": 0, "away_score": 0}', "reasoning"),
        ('{"home_score": 0, "away_score": 0, "reasoning": "x", "extra": 1}', "Extra inputs"),
    ],
)
def test_invalid_responses_are_rejected(text: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ContextSignalPayload.model_validate_json(text)


def test_system_prompt_contains_full_rubric_and_json_only_rule() -> None:
    for token in ("+3", "+2", "+1", " 0", "-1", "-2", "-3", "JSON", "reasoning"):
        assert token in SYSTEM_PROMPT
    assert "contradictory" in SYSTEM_PROMPT.lower()
    assert "foreign-language" in SYSTEM_PROMPT.lower()
    assert "no relevant news" in SYSTEM_PROMPT.lower()


def test_user_prompt_includes_fixture_news_and_missing_news_marker() -> None:
    prompt = build_user_prompt(FIXTURE, HOME_NEWS, ())

    assert "Fixture date: 2026-12-26" in prompt
    assert "League: E0" in prompt
    assert "Home team: Arsenal" in prompt
    assert "Away team: Chelsea" in prompt
    assert "[2026-12-21] Example Sports: Arsenal striker returns to full training" in prompt
    assert "Summary: The forward has recovered from a minor knock." in prompt
    assert "No relevant recent news found." in prompt


def test_scorer_sends_shared_prompt_and_stamps_metadata() -> None:
    llm = ScriptedLlm([_completion(_fixture_text("context_foreign_language.json"))])
    scorer = LlmContextScorer(llm=llm, clock=FixedClock())

    signal = scorer.score(FIXTURE, NEWS, content_hash="h" * 64)

    assert signal.home_score == 1
    assert signal.away_score == -1
    assert signal.source == "gemini"
    assert signal.model == "gemini-x"
    assert signal.created_at == NOW
    assert signal.content_hash == "h" * 64
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call["system_prompt"] == SYSTEM_PROMPT
    assert call["schema_name"] == "context_signal"
    assert call["schema"] == context_output_schema()
    assert "Arsenal striker returns to full training" in str(call["user_prompt"])


def test_scorer_retries_once_on_invalid_json_then_succeeds() -> None:
    valid = json.dumps(
        {"home_score": 0, "away_score": 0, "reasoning": "No relevant recent news for either team."}
    )
    llm = ScriptedLlm([_completion(_fixture_text("context_invalid.txt")), _completion(valid)])
    scorer = LlmContextScorer(llm=llm, clock=FixedClock())

    signal = scorer.score(FIXTURE, NEWS, content_hash="c" * 64)

    assert signal.home_score == 0
    assert signal.away_score == 0
    assert len(llm.calls) == 2
    assert "not valid JSON" not in str(llm.calls[0]["user_prompt"])
    assert str(llm.calls[1]["user_prompt"]).endswith(RETRY_SUFFIX)


def test_scorer_retries_on_schema_violation_then_gives_up() -> None:
    llm = ScriptedLlm(
        [
            _completion(_fixture_text("context_out_of_range.json")),
            _completion(_fixture_text("context_extra_key.json")),
        ]
    )
    scorer = LlmContextScorer(llm=llm, clock=FixedClock())

    with pytest.raises(InvalidContextResponseError, match="after 2 attempts"):
        scorer.score(FIXTURE, NEWS, content_hash="d" * 64)
    assert len(llm.calls) == 2


def test_scorer_surfaces_provider_request_errors_without_retrying_itself() -> None:
    llm = ScriptedLlm([LlmRequestError("provider down")])
    scorer = LlmContextScorer(llm=llm, clock=FixedClock())

    with pytest.raises(LlmRequestError, match="provider down"):
        scorer.score(FIXTURE, NEWS, content_hash="e" * 64)
    assert len(llm.calls) == 1


def test_scorer_requires_single_attempt_minimum() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        LlmContextScorer(llm=ScriptedLlm([]), clock=FixedClock(), max_attempts=0)


def test_fallback_wrapper_degrades_on_any_primary_exception() -> None:
    class BrokenScorer:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def score(self, fixture: Fixture, news: FixtureNews, *, content_hash: str) -> object:
            raise self._exc

    for exc in (LlmRequestError("timeout"), RuntimeError("unexpected")):
        fallback = FallbackContextScorer(
            primary=BrokenScorer(exc),  # type: ignore[arg-type]
            fallback=NullContextScorer(clock=FixedClock()),
            clock=FixedClock(),
        )

        signal = fallback.score(FIXTURE, NEWS, content_hash="f" * 64)

        assert signal.home_score == 0
        assert signal.away_score == 0
        assert signal.reasoning == "llm_unavailable"
        assert signal.source == "fallback"
        assert signal.model == "fallback"
        assert signal.created_at == NOW
        assert signal.content_hash == "f" * 64


def test_fallback_wrapper_passes_through_primary_signal() -> None:
    primary = LlmContextScorer(
        llm=ScriptedLlm([_completion(_fixture_text("context_no_news.json"))]),
        clock=FixedClock(),
    )
    fallback = FallbackContextScorer(
        primary=primary,
        fallback=NullContextScorer(clock=FixedClock()),
        clock=FixedClock(),
    )

    signal = fallback.score(FIXTURE, FixtureNews((), ()), content_hash="a" * 64)

    assert signal.source == "gemini"
    assert signal.reasoning.startswith("No relevant recent team news")


def test_null_scorer_returns_neutral_signal_with_null_provenance() -> None:
    scorer = NullContextScorer(clock=FixedClock())

    signal = scorer.score(FIXTURE, NEWS, content_hash="b" * 64)

    assert (signal.home_score, signal.away_score) == (0, 0)
    assert signal.reasoning == "llm_unavailable"
    assert signal.source == "null"
    assert signal.model == "none"
    assert signal.created_at == NOW
    assert signal.content_hash == "b" * 64
