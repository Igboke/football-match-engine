"""Fallback wrapper: turn any primary scorer failure into a neutral signal."""

from match_engine.application.dtos import FixtureNews
from match_engine.application.ports import Clock, ContextScorer
from match_engine.domain.context import neutral_context_signal
from match_engine.domain.models import ContextSignal, Fixture
from match_engine.logging_setup import get_logger

FALLBACK_SOURCE = "fallback"
FALLBACK_MODEL = "fallback"


class FallbackContextScorer:
    """Catch primary scorer failures, log a warning, and return zero adjustment."""

    def __init__(
        self,
        *,
        primary: ContextScorer,
        fallback: ContextScorer,
        clock: Clock,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._clock = clock
        self._logger = get_logger(__name__)

    def score(
        self,
        fixture: Fixture,
        news: FixtureNews,
        *,
        content_hash: str,
    ) -> ContextSignal:
        try:
            return self._primary.score(fixture, news, content_hash=content_hash)
        except Exception as exc:  # noqa: BLE001 - provider boundary must degrade gracefully
            self._logger.warning(
                "context_scorer_fallback",
                fixture=(
                    f"{fixture.fixture_date.isoformat()} {fixture.league_code} "
                    f"{fixture.home_team} vs {fixture.away_team}"
                ),
                error_type=type(exc).__name__,
                error=str(exc)[:300],
            )
            # Preserve the neutral metadata shape while making the fallback explicit.
            return neutral_context_signal(
                source=FALLBACK_SOURCE,
                model=FALLBACK_MODEL,
                created_at=self._clock.now(),
                content_hash=content_hash,
            )
