"""Pure context-adjustment math and deterministic content hashing.

The LLM research layer returns bounded scores, never probabilities. This module
turns a ``ContextSignal`` into a small symmetric shift in home-vs-away log odds
and turns a fixture plus its news into the cache key. Everything is stdlib-only
so the domain stays testable without network or ML libraries.
"""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from match_engine.domain.errors import InvalidAdjustmentConfigError
from match_engine.domain.models import ContextSignal, Fixture, NewsItem, Probabilities

NEUTRAL_REASONING = "llm_unavailable"
DEFAULT_LOG_ODDS_PER_POINT = 0.08
DEFAULT_MAX_LOG_ODDS_SHIFT = 0.30


@dataclass(frozen=True, slots=True)
class ContextAdjustmentConfig:
    """Bounded log-odds mapping from context score difference to probabilities."""

    log_odds_per_point: float = DEFAULT_LOG_ODDS_PER_POINT
    max_log_odds_shift: float = DEFAULT_MAX_LOG_ODDS_SHIFT

    def __post_init__(self) -> None:
        if not math.isfinite(self.log_odds_per_point) or self.log_odds_per_point < 0.0:
            raise InvalidAdjustmentConfigError(
                "log_odds_per_point must be finite and non-negative, "
                f"got {self.log_odds_per_point!r}"
            )
        if not math.isfinite(self.max_log_odds_shift) or self.max_log_odds_shift < 0.0:
            raise InvalidAdjustmentConfigError(
                "max_log_odds_shift must be finite and non-negative, "
                f"got {self.max_log_odds_shift!r}"
            )


DEFAULT_CONTEXT_ADJUSTMENT = ContextAdjustmentConfig()


def context_log_odds_shift(
    signal: ContextSignal,
    *,
    config: ContextAdjustmentConfig = DEFAULT_CONTEXT_ADJUSTMENT,
) -> float:
    """Map ``home_score - away_score`` to a clipped natural-log odds shift."""
    raw = config.log_odds_per_point * signal.score_difference
    limit = config.max_log_odds_shift
    return max(-limit, min(limit, raw))


def adjust_probabilities(
    probabilities: Probabilities,
    signal: ContextSignal,
    *,
    config: ContextAdjustmentConfig = DEFAULT_CONTEXT_ADJUSTMENT,
) -> Probabilities:
    """Apply a bounded symmetric log-odds tilt to home/away, keeping draw.

    ``p'_home ∝ p_home * exp(+shift/2)`` and ``p'_away ∝ p_away * exp(-shift/2)``
    leave the draw relative to the home/away geometric mean unchanged; the
    result is renormalized so the three-way distribution stays valid.
    """
    shift = context_log_odds_shift(signal, config=config)
    if shift == 0.0:
        return probabilities
    home = probabilities.home * math.exp(shift / 2.0)
    away = probabilities.away * math.exp(-shift / 2.0)
    draw = probabilities.draw
    total = home + draw + away
    return Probabilities(home=home / total, draw=draw / total, away=away / total)


def neutral_context_signal(
    *,
    source: str,
    model: str,
    created_at: datetime,
    content_hash: str,
    reasoning: str = NEUTRAL_REASONING,
) -> ContextSignal:
    """Construct a zero-score signal used by null and fallback scorers."""
    return ContextSignal(
        home_score=0,
        away_score=0,
        reasoning=reasoning,
        source=source,
        model=model,
        created_at=created_at,
        content_hash=content_hash,
    )


def context_content_hash(
    fixture: Fixture,
    home_news: Sequence[NewsItem],
    away_news: Sequence[NewsItem],
) -> str:
    """Hash the fixture and ordered news content used for the signal cache."""
    payload = {
        "fixture": {
            "date": fixture.fixture_date.isoformat(),
            "league": fixture.league_code,
            "home": fixture.home_team,
            "away": fixture.away_team,
        },
        "home_news": [_news_payload(item) for item in home_news],
        "away_news": [_news_payload(item) for item in away_news],
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _news_payload(item: NewsItem) -> dict[str, str | None]:
    return {
        "title": item.title,
        "url": item.url,
        "source": item.source,
        "published_at": item.published_at.isoformat() if item.published_at is not None else None,
        "summary": item.summary,
    }
