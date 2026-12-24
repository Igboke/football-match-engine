"""Research context use-case orchestration tests with in-memory fakes."""

from datetime import UTC, date, datetime

import pytest

from match_engine.application.dtos import FixtureNews
from match_engine.application.use_cases.research_context import (
    ContextFixtureResult,
    ResearchContextUseCase,
)
from match_engine.domain.context import (
    ContextAdjustmentConfig,
    context_content_hash,
    neutral_context_signal,
)
from match_engine.domain.models import ContextSignal, Fixture, NewsItem

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
FIXTURE = Fixture(
    fixture_date=date(2026, 12, 26),
    league_code="E0",
    home_team="Arsenal",
    away_team="Chelsea",
)
HOME_NEWS = (
    NewsItem(
        title="Arsenal striker returns to training",
        url="https://news.example.test/a",
        source="Example Sports",
        published_at=NOW,
        summary="Available again.",
    ),
)


class FakeNews:
    def __init__(self, news: FixtureNews) -> None:
        self.news = news
        self.calls: list[Fixture] = []

    def fetch(self, fixture: Fixture) -> FixtureNews:
        self.calls.append(fixture)
        return self.news


class MemorySignalRepository:
    def __init__(self) -> None:
        self.saved: list[tuple[Fixture, ContextSignal]] = []
        self.store: dict[str, ContextSignal] = {}

    def get(self, content_hash: str) -> ContextSignal | None:
        return self.store.get(content_hash)

    def save(self, fixture: Fixture, signal: ContextSignal) -> None:
        self.saved.append((fixture, signal))
        self.store[signal.content_hash] = signal


class FakeScorer:
    def __init__(self, signals: list[ContextSignal] | None = None) -> None:
        self.calls: list[tuple[Fixture, FixtureNews, str]] = []
        self._signals = list(signals or [])
        self._index = 0

    def score(
        self,
        fixture: Fixture,
        news: FixtureNews,
        *,
        content_hash: str,
    ) -> ContextSignal:
        self.calls.append((fixture, news, content_hash))
        if self._index < len(self._signals):
            candidate = self._signals[self._index]
            self._index += 1
            if candidate.content_hash == content_hash:
                return candidate
            return ContextSignal(
                home_score=candidate.home_score,
                away_score=candidate.away_score,
                reasoning=candidate.reasoning,
                source=candidate.source,
                model=candidate.model,
                created_at=candidate.created_at,
                content_hash=content_hash,
            )
        return ContextSignal(
            home_score=2,
            away_score=0,
            reasoning="Home side boosted by returning striker.",
            source="gemini",
            model="gemini-2.5-flash",
            created_at=NOW,
            content_hash=content_hash,
        )


def _news() -> FixtureNews:
    return FixtureNews(home_items=HOME_NEWS, away_items=())


def _use_case(
    *,
    news: FakeNews | None = None,
    repository: MemorySignalRepository | None = None,
    scorer: FakeScorer | None = None,
    adjustment: ContextAdjustmentConfig | None = None,
) -> tuple[ResearchContextUseCase, FakeNews, MemorySignalRepository, FakeScorer]:
    news_port = news or FakeNews(_news())
    repo = repository or MemorySignalRepository()
    scorer_port = scorer or FakeScorer()
    use_case = ResearchContextUseCase(
        news=news_port,
        signals=repo,
        scorer=scorer_port,
        adjustment=adjustment or ContextAdjustmentConfig(),
    )
    return use_case, news_port, repo, scorer_port


def test_first_run_scores_persists_and_reports_shift() -> None:
    use_case, news, repo, scorer = _use_case()

    report = use_case.run([FIXTURE])

    assert len(report.results) == 1
    result = report.results[0]
    assert isinstance(result, ContextFixtureResult)
    assert result.fixture == FIXTURE
    assert result.home_news_count == 1
    assert result.away_news_count == 0
    assert result.cache_hit is False
    assert result.signal.source == "gemini"
    assert result.log_odds_shift == pytest.approx(0.16)
    assert len(news.calls) == 1
    assert len(scorer.calls) == 1
    assert len(repo.saved) == 1
    expected_hash = context_content_hash(FIXTURE, _news().home_items, ())
    assert repo.saved[0][1].content_hash == expected_hash


def test_second_run_same_fixture_and_news_is_served_from_cache_without_scorer() -> None:
    use_case, news, _repo, scorer = _use_case()

    first = use_case.run([FIXTURE])
    second = use_case.run([FIXTURE])

    assert first.results[0].cache_hit is False
    assert second.results[0].cache_hit is True
    assert second.results[0].signal == first.results[0].signal
    assert len(news.calls) == 2
    assert len(scorer.calls) == 1


def test_changed_news_triggers_a_new_score_even_for_same_fixture() -> None:
    class MutableNews:
        def __init__(self) -> None:
            self.items = HOME_NEWS

        def fetch(self, fixture: Fixture) -> FixtureNews:
            return FixtureNews(home_items=self.items, away_items=())

    news = MutableNews()
    repo = MemorySignalRepository()
    scorer = FakeScorer()
    use_case = ResearchContextUseCase(news=news, signals=repo, scorer=scorer)

    first = use_case.run([FIXTURE])
    news.items = (
        NewsItem(
            title="Arsenal key defender suspended",
            url="https://news.example.test/b",
            source="Example Sports",
            published_at=NOW,
            summary="",
        ),
    )
    second = use_case.run([FIXTURE])

    assert first.results[0].cache_hit is False
    assert second.results[0].cache_hit is False
    assert first.results[0].signal.content_hash != second.results[0].signal.content_hash
    assert len(scorer.calls) == 2
    assert len(repo.saved) == 2


def test_valid_zero_score_signal_is_cached_but_fallback_and_null_are_not() -> None:
    hash_value = context_content_hash(FIXTURE, (), ())
    valid_zero = ContextSignal(
        home_score=0,
        away_score=0,
        reasoning="No relevant recent news for either team.",
        source="gemini",
        model="gemini-2.5-flash",
        created_at=NOW,
        content_hash=hash_value,
    )
    fallback = neutral_context_signal(
        source="fallback",
        model="fallback",
        created_at=NOW,
        content_hash=hash_value,
    )
    null = neutral_context_signal(
        source="null",
        model="none",
        created_at=NOW,
        content_hash=hash_value,
    )
    empty_news = FakeNews(FixtureNews(home_items=(), away_items=()))

    repo_valid = MemorySignalRepository()
    use_case_valid, _, _, scorer_valid = _use_case(
        news=empty_news, repository=repo_valid, scorer=FakeScorer([valid_zero])
    )
    report_valid = use_case_valid.run([FIXTURE])
    assert report_valid.results[0].signal.source == "gemini"
    assert len(repo_valid.saved) == 1
    assert len(scorer_valid.calls) == 1
    cached = use_case_valid.run([FIXTURE])
    assert cached.results[0].cache_hit is True
    assert len(scorer_valid.calls) == 1

    for neutral in (fallback, null):
        repo = MemorySignalRepository()
        use_case, _, _, scorer = _use_case(
            news=empty_news, repository=repo, scorer=FakeScorer([neutral, neutral])
        )
        first = use_case.run([FIXTURE])
        second = use_case.run([FIXTURE])
        assert first.results[0].signal.source in {"fallback", "null"}
        assert first.results[0].log_odds_shift == 0.0
        assert second.results[0].cache_hit is False
        assert repo.saved == []
        assert len(scorer.calls) == 2


def test_scorer_hash_mismatch_is_rejected() -> None:
    class WrongHashScorer:
        def score(self, fixture: Fixture, news: FixtureNews, *, content_hash: str) -> ContextSignal:
            return ContextSignal(
                home_score=1,
                away_score=0,
                reasoning="Wrong hash.",
                source="gemini",
                model="m",
                created_at=NOW,
                content_hash="0" * 64,
            )

    use_case = ResearchContextUseCase(
        news=FakeNews(_news()),
        signals=MemorySignalRepository(),
        scorer=WrongHashScorer(),
    )

    with pytest.raises(ValueError, match="content_hash"):
        use_case.run([FIXTURE])


def test_multiple_fixtures_processed_in_order_and_adjustment_config_is_honored() -> None:
    other = Fixture(
        fixture_date=date(2026, 12, 27),
        league_code="SP1",
        home_team="Real Madrid",
        away_team="Sevilla",
    )
    use_case, _, _, scorer = _use_case(
        adjustment=ContextAdjustmentConfig(log_odds_per_point=0.01, max_log_odds_shift=0.05)
    )

    report = use_case.run([FIXTURE, other])

    assert [result.fixture for result in report.results] == [FIXTURE, other]
    assert [result.log_odds_shift for result in report.results] == [
        pytest.approx(0.02),
        pytest.approx(0.02),
    ]
    assert len(scorer.calls) == 2
