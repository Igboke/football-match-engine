"""Pure context-domain values, hashing, and bounded probability adjustment."""

import math
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from match_engine.domain.context import (
    ContextAdjustmentConfig,
    adjust_probabilities,
    context_content_hash,
    context_log_odds_shift,
    neutral_context_signal,
)
from match_engine.domain.errors import (
    InvalidAdjustmentConfigError,
    InvalidContextSignalError,
    InvalidFixtureError,
    InvalidNewsItemError,
)
from match_engine.domain.models import ContextSignal, Fixture, NewsItem, Probabilities

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
FIXTURE = Fixture(
    fixture_date=date(2026, 12, 26),
    league_code="E0",
    home_team="Arsenal",
    away_team="Chelsea",
)
NEWS = (
    NewsItem(
        title="Arsenal striker returns to training",
        url="https://news.example.test/a",
        source="Example Sports",
        published_at=NOW - timedelta(days=1),
        summary="The forward is available.",
    ),
)


def _signal(home: int = 1, away: int = 0) -> ContextSignal:
    return ContextSignal(
        home_score=home,
        away_score=away,
        reasoning="Key news favors the home side.",
        source="gemini",
        model="gemini-2.5-flash",
        created_at=NOW,
        content_hash="a" * 64,
    )


def test_fixture_validates_fields() -> None:
    assert FIXTURE.home_team == "Arsenal"

    with pytest.raises(InvalidFixtureError, match="must differ"):
        Fixture(date(2026, 12, 26), "E0", "Arsenal", "Arsenal")
    with pytest.raises(InvalidFixtureError, match="league_code"):
        Fixture(date(2026, 12, 26), " ", "Arsenal", "Chelsea")
    with pytest.raises(InvalidFixtureError, match="team names"):
        Fixture(date(2026, 12, 26), "E0", "Arsenal", "")
    with pytest.raises(InvalidFixtureError, match="fixture_date"):
        Fixture(datetime(2026, 12, 26, tzinfo=UTC), "E0", "Arsenal", "Chelsea")  # type: ignore[arg-type]


def test_news_item_validates_fields() -> None:
    item = NewsItem("Title", "https://example.test", "Source")
    assert item.published_at is None
    assert item.summary == ""

    with pytest.raises(InvalidNewsItemError, match="title"):
        NewsItem(" ", "https://example.test", "Source")
    with pytest.raises(InvalidNewsItemError, match="url"):
        NewsItem("Title", "", "Source")
    with pytest.raises(InvalidNewsItemError, match="source"):
        NewsItem("Title", "https://example.test", "")
    with pytest.raises(InvalidNewsItemError, match="summary"):
        NewsItem("Title", "https://example.test", "Source", summary=None)  # type: ignore[arg-type]
    with pytest.raises(InvalidNewsItemError, match="timezone-aware"):
        NewsItem("Title", "https://example.test", "Source", published_at=datetime(2026, 12, 24))
    aware_other_zone = datetime(2026, 12, 24, 12, 0, tzinfo=timezone(timedelta(hours=1)))
    assert NewsItem("T", "https://example.test", "S", published_at=aware_other_zone).published_at


def test_context_signal_accepts_boundaries_and_computes_difference() -> None:
    low = _signal(-3, 3)
    high = _signal(3, -3)

    assert low.score_difference == -6
    assert high.score_difference == 6


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("home_score", 4, "home_score must be between"),
        ("away_score", -4, "away_score must be between"),
        ("home_score", True, "home_score must be an integer"),
        ("away_score", 1.0, "away_score must be an integer"),
        ("reasoning", " ", "reasoning must be a non-empty string"),
        ("reasoning", "x" * 281, "at most 280"),
        ("source", "", "source must be a non-empty string"),
        ("model", " ", "model must be a non-empty string"),
        ("content_hash", "", "content_hash must be a non-empty string"),
        ("created_at", datetime(2026, 12, 24), "created_at must be timezone-aware"),
    ],
)
def test_context_signal_rejects_invalid_values(field: str, value: object, message: str) -> None:
    fields: dict[str, object] = {
        "home_score": 0,
        "away_score": 0,
        "reasoning": "Neutral.",
        "source": "gemini",
        "model": "m",
        "created_at": NOW,
        "content_hash": "a" * 64,
    }
    fields[field] = value
    with pytest.raises(InvalidContextSignalError, match=message):
        ContextSignal(**fields)  # type: ignore[arg-type]


def test_neutral_signal_has_zero_scores_and_metadata() -> None:
    signal = neutral_context_signal(
        source="fallback",
        model="fallback",
        created_at=NOW,
        content_hash="b" * 64,
    )

    assert signal.home_score == 0
    assert signal.away_score == 0
    assert signal.reasoning == "llm_unavailable"
    assert signal.source == "fallback"
    assert signal.model == "fallback"
    assert signal.content_hash == "b" * 64


def test_adjustment_config_validates_values() -> None:
    with pytest.raises(InvalidAdjustmentConfigError, match="log_odds_per_point"):
        ContextAdjustmentConfig(log_odds_per_point=-0.1)
    with pytest.raises(InvalidAdjustmentConfigError, match="max_log_odds_shift"):
        ContextAdjustmentConfig(max_log_odds_shift=float("nan"))
    with pytest.raises(InvalidAdjustmentConfigError, match="log_odds_per_point"):
        ContextAdjustmentConfig(log_odds_per_point=float("inf"))


def test_log_odds_shift_is_linear_then_clipped_and_symmetric() -> None:
    assert context_log_odds_shift(_signal(0, 0)) == 0.0
    assert context_log_odds_shift(_signal(1, 0)) == pytest.approx(0.08)
    assert context_log_odds_shift(_signal(-1, 0)) == pytest.approx(-0.08)
    assert context_log_odds_shift(_signal(3, -3)) == pytest.approx(0.30)
    assert context_log_odds_shift(_signal(-3, 3)) == pytest.approx(-0.30)
    capped = ContextAdjustmentConfig(log_odds_per_point=0.02, max_log_odds_shift=0.15)
    assert context_log_odds_shift(_signal(2, 0), config=capped) == pytest.approx(0.04)
    assert context_log_odds_shift(_signal(3, -3), config=capped) == pytest.approx(0.12)
    tighter = ContextAdjustmentConfig(log_odds_per_point=0.04, max_log_odds_shift=0.15)
    assert context_log_odds_shift(_signal(3, -3), config=tighter) == pytest.approx(0.15)


def test_adjust_probabilities_is_identity_for_neutral_signal() -> None:
    base = Probabilities(home=0.5, draw=0.25, away=0.25)
    signal = _signal(0, 0)

    adjusted = adjust_probabilities(base, signal)

    assert adjusted is base


def test_adjust_probabilities_moves_log_odds_by_bounded_shift() -> None:
    base = Probabilities(home=0.5, draw=0.25, away=0.25)
    signal = _signal(2, 0)

    adjusted = adjust_probabilities(base, signal)

    assert adjusted.home + adjusted.draw + adjusted.away == pytest.approx(1.0)
    assert adjusted.home > base.home
    assert adjusted.away < base.away
    expected_home = 0.5 * math.exp(0.16 / 2)
    expected_away = 0.25 * math.exp(-0.16 / 2)
    total = expected_home + 0.25 + expected_away
    assert adjusted.home == pytest.approx(expected_home / total)
    assert adjusted.draw == pytest.approx(0.25 / total)
    assert adjusted.away == pytest.approx(expected_away / total)
    # Home:away odds ratio moves by exactly exp(shift) = exp(0.16).
    base_ratio = base.home / base.away
    adjusted_ratio = adjusted.home / adjusted.away
    assert adjusted_ratio / base_ratio == pytest.approx(math.exp(0.16))


def test_adjust_probabilities_is_symmetric_under_side_swap() -> None:
    base = Probabilities(home=0.6, draw=0.2, away=0.2)
    swapped_base = Probabilities(home=base.away, draw=base.draw, away=base.home)
    signal = _signal(3, -1)
    swapped_signal = _signal(-1, 3)

    adjusted = adjust_probabilities(base, signal)
    swapped = adjust_probabilities(swapped_base, swapped_signal)

    assert swapped.home == pytest.approx(adjusted.away)
    assert swapped.draw == pytest.approx(adjusted.draw)
    assert swapped.away == pytest.approx(adjusted.home)


def test_adjust_probabilities_is_bounded_for_extreme_scores() -> None:
    base = Probabilities(home=0.5, draw=0.25, away=0.25)
    adjusted = adjust_probabilities(base, _signal(3, -3))

    ratio = adjusted.home / adjusted.away
    assert ratio == pytest.approx((base.home / base.away) * math.exp(0.30))


def test_adjust_probabilities_preserves_degenerate_base_distribution() -> None:
    base = Probabilities(home=1.0, draw=0.0, away=0.0)

    adjusted = adjust_probabilities(base, _signal(-3, 3))

    assert adjusted.home == pytest.approx(1.0)
    assert adjusted.draw == 0.0
    assert adjusted.away == 0.0
    assert adjusted.home + adjusted.draw + adjusted.away == pytest.approx(1.0)


def test_content_hash_is_deterministic_and_sensitive_to_fixture_and_news() -> None:
    first = context_content_hash(FIXTURE, NEWS, ())
    second = context_content_hash(FIXTURE, NEWS, ())

    assert first == second
    assert len(first) == 64
    other_fixture = Fixture(date(2026, 12, 27), "E0", "Arsenal", "Chelsea")
    assert context_content_hash(other_fixture, NEWS, ()) != first
    assert context_content_hash(FIXTURE, (), NEWS) != first
    changed_news = (
        NewsItem(
            title="Changed headline",
            url="https://news.example.test/a",
            source="Example Sports",
            published_at=NEWS[0].published_at,
            summary=NEWS[0].summary,
        ),
    )
    assert context_content_hash(FIXTURE, changed_news, ()) != first
