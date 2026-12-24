"""Neutral scorer used when no LLM key is configured or provider is disabled."""

from match_engine.application.dtos import FixtureNews
from match_engine.application.ports import Clock
from match_engine.domain.context import neutral_context_signal
from match_engine.domain.models import ContextSignal, Fixture

NULL_SOURCE = "null"
NULL_MODEL = "none"


class NullContextScorer:
    """Always returns a valid zero-score signal; performs no network calls."""

    def __init__(self, *, clock: Clock) -> None:
        self._clock = clock

    def score(
        self,
        fixture: Fixture,
        news: FixtureNews,
        *,
        content_hash: str,
    ) -> ContextSignal:
        del fixture, news
        return neutral_context_signal(
            source=NULL_SOURCE,
            model=NULL_MODEL,
            created_at=self._clock.now(),
            content_hash=content_hash,
        )
