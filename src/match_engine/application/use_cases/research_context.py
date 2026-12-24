"""Research match context from recent news and an LLM behind ports.

The use case is orchestration only: fetch news, hash fixture+news, serve a
cached signal when present (no LLM call), otherwise ask the configured scorer,
persist cacheable results, and report the bounded log-odds shift. Provider
failures are turned into neutral signals by the scorer wrapper, never here.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from match_engine.application.ports import (
    ContextScorer,
    ContextSignalRepository,
    NewsProvider,
)
from match_engine.domain.context import (
    DEFAULT_CONTEXT_ADJUSTMENT,
    ContextAdjustmentConfig,
    context_content_hash,
    context_log_odds_shift,
)
from match_engine.domain.models import ContextSignal, Fixture

NON_CACHEABLE_SOURCES = frozenset({"fallback", "null"})


@dataclass(frozen=True, slots=True)
class ContextFixtureResult:
    """Everything ``context`` reports for one fixture."""

    fixture: Fixture
    home_news_count: int
    away_news_count: int
    signal: ContextSignal
    cache_hit: bool
    log_odds_shift: float


@dataclass(frozen=True, slots=True)
class ResearchContextReport:
    """Per-fixture results for one ``context`` invocation."""

    results: tuple[ContextFixtureResult, ...]


class ResearchContextUseCase:
    """Build cached, bounded context signals for upcoming fixtures."""

    def __init__(
        self,
        *,
        news: NewsProvider,
        signals: ContextSignalRepository,
        scorer: ContextScorer,
        adjustment: ContextAdjustmentConfig = DEFAULT_CONTEXT_ADJUSTMENT,
    ) -> None:
        self._news = news
        self._signals = signals
        self._scorer = scorer
        self._adjustment = adjustment

    def run(self, fixtures: Sequence[Fixture]) -> ResearchContextReport:
        """Research each fixture in input order, using the signal cache."""
        results: list[ContextFixtureResult] = []
        for fixture in fixtures:
            news = self._news.fetch(fixture)
            content_hash = context_content_hash(fixture, news.home_items, news.away_items)
            cached = self._signals.get(content_hash)
            if cached is not None:
                signal = cached
                cache_hit = True
            else:
                signal = self._scorer.score(fixture, news, content_hash=content_hash)
                if signal.content_hash != content_hash:
                    raise ValueError(
                        "context scorer returned content_hash "
                        f"{signal.content_hash!r} for key {content_hash!r}"
                    )
                cache_hit = False
                if signal.source not in NON_CACHEABLE_SOURCES:
                    self._signals.save(fixture, signal)
            results.append(
                ContextFixtureResult(
                    fixture=fixture,
                    home_news_count=len(news.home_items),
                    away_news_count=len(news.away_items),
                    signal=signal,
                    cache_hit=cache_hit,
                    log_odds_shift=context_log_odds_shift(signal, config=self._adjustment),
                )
            )
        return ResearchContextReport(results=tuple(results))
