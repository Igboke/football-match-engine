"""Pure betting value math for the Phase 6 backtest (decision D-004/D-008).

Everything here is inspectable stdlib Python: implied probability, overround
margin, margin-normalized fair probabilities/odds, expected value, one-side
value-pick selection, flat-stake simulation, max drawdown, and longest losing
run. No I/O, no third-party libraries, no knowledge of persistence or reports.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from match_engine.domain.errors import InvalidOddsError
from match_engine.domain.models import Odds, Outcome, Probabilities

_OUTCOMES: tuple[Outcome, ...] = (Outcome.HOME, Outcome.DRAW, Outcome.AWAY)


def _validate_probability(value: float) -> None:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"probability must be finite and within [0, 1], got {value!r}")


def _validate_decimal_odds(value: float) -> None:
    if not math.isfinite(value) or value <= 1.0:
        raise InvalidOddsError(f"decimal odds must be finite and greater than 1.0, got {value!r}")


def implied_probability(decimal_odds: float) -> float:
    """Return the raw implied probability ``1 / decimal_odds``."""
    _validate_decimal_odds(decimal_odds)
    return 1.0 / decimal_odds


def _complete_odds(odds: Odds) -> tuple[float, float, float]:
    home, draw, away = odds.home, odds.draw, odds.away
    if home is None or draw is None or away is None:
        raise ValueError("all three bookmaker odds are required")
    return (home, draw, away)


def overround(odds: Odds) -> float:
    """Return the bookmaker overround ``Σ (1 / o_i)`` (``>= 1`` typical)."""
    prices = _complete_odds(odds)
    return sum(implied_probability(price) for price in prices)


def bookmaker_margin(odds: Odds) -> float:
    """Return the bookmaker margin ``Σ (1 / o_i) - 1`` (e.g. 0.05 = 5%)."""
    return overround(odds) - 1.0


def fair_probabilities(odds: Odds) -> Probabilities:
    """Return margin-normalized implied probabilities (sum to 1)."""
    prices = _complete_odds(odds)
    raw = tuple(implied_probability(price) for price in prices)
    total = sum(raw)
    if total <= 0.0 or not math.isfinite(total):  # pragma: no cover - validated odds
        raise ValueError("odds produce an invalid overround")
    return Probabilities(
        home=raw[0] / total,
        draw=raw[1] / total,
        away=raw[2] / total,
    )


def fair_decimal_odds(odds: Odds) -> tuple[float, float, float]:
    """Return fair decimal odds derived from margin-normalized probabilities."""
    fair = fair_probabilities(odds)
    return (
        1.0 / fair.home,
        1.0 / fair.draw,
        1.0 / fair.away,
    )


def odds_for_margin(fair: Probabilities, margin: float) -> Odds:
    """Build decimal odds from fair probabilities with exact overround ``margin``.

    Margin is added as an equal probability mark-up across the three outcomes:
    ``q_i = p_i + margin / 3`` (so ``Σ q_i = 1 + margin``) and ``o_i = 1 / q_i``.
    This keeps every decimal price finite and greater than 1.0 even for extreme
    favourites where multiplicative scaling would drive a price below 1.0.
    Requires ``margin >= 0`` and positive fair probabilities with
    ``p_i + margin / 3 < 1`` for every side.
    """
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError(f"margin must be finite and >= 0, got {margin!r}")
    if any(probability <= 0.0 for probability in fair.as_tuple()):
        raise ValueError("fair probabilities must be positive to derive odds")
    step = margin / 3.0
    prices: list[float] = []
    for probability in fair.as_tuple():
        implied = probability + step
        if implied >= 1.0:
            raise ValueError(
                "fair probability plus margin share must stay below 1.0 to yield valid decimal odds"
            )
        price = 1.0 / implied
        _validate_decimal_odds(price)
        prices.append(price)
    return Odds(home=prices[0], draw=prices[1], away=prices[2])


def expected_value(probability: float, decimal_odds: float) -> float:
    """Return EV per 1-unit stake: ``probability * decimal_odds - 1``."""
    _validate_probability(probability)
    _validate_decimal_odds(decimal_odds)
    return probability * decimal_odds - 1.0


@dataclass(frozen=True, slots=True)
class ValuePick:
    """One chosen side and its offered/fair EV details."""

    outcome: Outcome
    probability: float
    odds: float
    fair_odds: float
    margin: float
    ev_offered: float
    ev_fair: float


def select_value_pick(
    probabilities: Probabilities,
    odds: Odds,
    *,
    threshold: float,
) -> ValuePick | None:
    """Pick the single highest-EV side if its offered EV strictly beats θ.

    Ties in EV are broken HOME > DRAW > AWAY. Returns ``None`` when no side
    exceeds ``threshold`` or when odds are incomplete (the caller counts the
    match as having missing odds).
    """
    if not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    if not odds.is_complete:
        return None
    prices = _complete_odds(odds)
    fair_prices = fair_decimal_odds(odds)
    margin = bookmaker_margin(odds)
    best: ValuePick | None = None
    for outcome, price, fair_price in zip(_OUTCOMES, prices, fair_prices, strict=True):
        probability = probabilities.probability(outcome)
        candidate = ValuePick(
            outcome=outcome,
            probability=probability,
            odds=price,
            fair_odds=fair_price,
            margin=margin,
            ev_offered=expected_value(probability, price),
            ev_fair=expected_value(probability, fair_price),
        )
        if best is None or candidate.ev_offered > best.ev_offered:
            best = candidate
    if best is None:  # pragma: no cover - complete odds always have 3 sides
        return None
    if best.ev_offered > threshold:
        return best
    return None


@dataclass(frozen=True, slots=True)
class BetResult:
    """One settled flat-stake bet used by the pure simulation helpers."""

    odds: float
    won: bool

    def __post_init__(self) -> None:
        _validate_decimal_odds(self.odds)


@dataclass(frozen=True, slots=True)
class BettingStats:
    """Aggregate results of a sequence of flat-stake BetResult values."""

    bets: int
    wins: int
    total_staked: float
    profit: float
    hit_rate: float | None
    average_odds: float | None
    roi: float | None
    max_drawdown: float
    longest_losing_run: int


def simulate_flat_bets(
    results: Sequence[BetResult],
    *,
    stake: float = 1.0,
) -> BettingStats:
    """Simulate fixed-stake bets in the given (chronological) order.

    Empty input returns zero stakes/profit/drawdown/loss-run and ``None`` for
    undefined ratios (never a misleading 0% ROI). Max drawdown is measured in
    stake units from a starting cumulative-profit peak of zero.
    """
    if not math.isfinite(stake) or stake <= 0.0:
        raise ValueError(f"stake must be finite and > 0, got {stake!r}")
    if not results:
        return BettingStats(
            bets=0,
            wins=0,
            total_staked=0.0,
            profit=0.0,
            hit_rate=None,
            average_odds=None,
            roi=None,
            max_drawdown=0.0,
            longest_losing_run=0,
        )

    wins = 0
    profit = 0.0
    cumulative = 0.0
    peak = 0.0
    max_drawdown = 0.0
    current_losing_run = 0
    longest_losing_run = 0
    odds_sum = 0.0
    for result in results:
        if result.won:
            wins += 1
            profit += stake * (result.odds - 1.0)
            cumulative += stake * (result.odds - 1.0)
            current_losing_run = 0
        else:
            profit -= stake
            cumulative -= stake
            current_losing_run += 1
            if current_losing_run > longest_losing_run:
                longest_losing_run = current_losing_run
        peak = max(peak, cumulative)
        drawdown = peak - cumulative
        if drawdown > max_drawdown:
            max_drawdown = drawdown
        odds_sum += result.odds

    total_staked = stake * len(results)
    return BettingStats(
        bets=len(results),
        wins=wins,
        total_staked=total_staked,
        profit=profit,
        hit_rate=wins / len(results),
        average_odds=odds_sum / len(results),
        roi=profit / total_staked,
        max_drawdown=max_drawdown,
        longest_losing_run=longest_losing_run,
    )
