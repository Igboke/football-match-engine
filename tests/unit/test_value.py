"""Hand-checked pure value math and flat-stake simulation tests."""

import math

import pytest

from match_engine.domain.errors import InvalidOddsError
from match_engine.domain.models import Odds, Outcome, Probabilities
from match_engine.domain.value import (
    BetResult,
    bookmaker_margin,
    expected_value,
    fair_decimal_odds,
    fair_probabilities,
    implied_probability,
    odds_for_margin,
    overround,
    select_value_pick,
    simulate_flat_bets,
)


def test_implied_probability_and_overround_hand_values() -> None:
    assert implied_probability(2.0) == pytest.approx(0.5)
    assert implied_probability(4.0) == pytest.approx(0.25)
    even = Odds(2.0, 4.0, 4.0)
    assert overround(even) == pytest.approx(1.0)
    assert bookmaker_margin(even) == pytest.approx(0.0)

    # 1/1.9 + 1/3.5 + 1/4.0 = 0.526315789 + 0.285714286 + 0.25
    priced = Odds(1.9, 3.5, 4.0)
    total = 1 / 1.9 + 1 / 3.5 + 1 / 4.0
    assert overround(priced) == pytest.approx(total)
    assert bookmaker_margin(priced) == pytest.approx(total - 1.0)


def test_fair_probabilities_and_fair_odds_normalize_out_margin() -> None:
    odds = Odds(1.9, 3.5, 4.0)
    total = 1 / 1.9 + 1 / 3.5 + 1 / 4.0
    fair = fair_probabilities(odds)
    assert fair.as_tuple() == pytest.approx((1 / 1.9 / total, 1 / 3.5 / total, 1 / 4.0 / total))
    assert sum(fair.as_tuple()) == pytest.approx(1.0)
    fair_odds = fair_decimal_odds(odds)
    assert fair_odds == pytest.approx((1 / fair.home, 1 / fair.draw, 1 / fair.away))
    # Fair odds are the offered odds scaled up by total overround.
    assert fair_odds == pytest.approx((1.9 * total, 3.5 * total, 4.0 * total))


def test_odds_for_margin_produces_exact_requested_overround() -> None:
    fair = Probabilities(0.5, 0.25, 0.25)
    for margin in (0.0, 0.025, 0.05, 0.075, 0.10, 0.15):
        odds = odds_for_margin(fair, margin)
        assert odds.is_complete
        assert overround(odds) == pytest.approx(1.0 + margin)
        assert bookmaker_margin(odds) == pytest.approx(margin)
    assert odds_for_margin(fair, 0.0) == Odds(2.0, 4.0, 4.0)
    # Margin is an equal probability mark-up on all three sides.
    assert odds_for_margin(fair, 0.15) == Odds(
        1 / (0.5 + 0.05),
        1 / (0.25 + 0.05),
        1 / (0.25 + 0.05),
    )


def test_expected_value_known_values() -> None:
    assert expected_value(0.5, 2.0) == pytest.approx(0.0)
    assert expected_value(0.6, 2.0) == pytest.approx(0.2)
    assert expected_value(0.2, 4.0) == pytest.approx(-0.2)


def test_select_value_pick_chooses_best_ev_side_with_threshold() -> None:
    odds = Odds(2.0, 4.0, 4.0)  # fair odds, zero margin
    probabilities = Probabilities(0.5, 0.3, 0.2)
    # EVs: home 0.0, draw 0.2, away -0.2 -> draw is best.
    pick = select_value_pick(probabilities, odds, threshold=0.05)
    assert pick is not None
    assert pick.outcome is Outcome.DRAW
    assert pick.probability == pytest.approx(0.3)
    assert pick.odds == 4.0
    assert pick.fair_odds == pytest.approx(4.0)
    assert pick.margin == pytest.approx(0.0)
    assert pick.ev_offered == pytest.approx(0.2)
    assert pick.ev_fair == pytest.approx(0.2)

    # Probability 0.5 at odds 2.0 has EV exactly 0.0: must NOT pass a 0.0
    # threshold because selection is strict (`>`).
    no_edge = Probabilities(0.5, 0.25, 0.25)
    assert select_value_pick(no_edge, Odds(2.0, 4.0, 4.0), threshold=0.0) is None
    assert select_value_pick(no_edge, Odds(2.0, 4.0, 4.0), threshold=-0.01) is not None


def test_select_value_pick_breaks_ev_ties_home_then_draw_then_away() -> None:
    odds = Odds(4.0, 4.0, 4.0)
    uniform = Probabilities(1 / 3, 1 / 3, 1 / 3)
    pick = select_value_pick(uniform, odds, threshold=0.0)
    assert pick is not None
    assert pick.outcome is Outcome.HOME


def test_select_value_pick_returns_none_for_incomplete_odds() -> None:
    probabilities = Probabilities(0.6, 0.2, 0.2)
    assert select_value_pick(probabilities, Odds(None, 4.0, 4.0), threshold=0.0) is None
    assert select_value_pick(probabilities, Odds(2.0, 4.0, None), threshold=0.0) is None


def test_select_value_pick_uses_margin_adjusted_fair_odds() -> None:
    odds = Odds(1.9, 3.5, 4.0)
    total = 1 / 1.9 + 1 / 3.5 + 1 / 4.0
    probabilities = Probabilities(1 / 1.9 / total, 1 / 3.5 / total, 1 / 4.0 / total)
    # Offered EV is negative by the bookmaker's margin, so theta=0 rejects
    # every side even though the fair-odds EV is exactly zero.
    assert select_value_pick(probabilities, odds, threshold=0.0) is None
    pick = select_value_pick(probabilities, odds, threshold=-0.1)
    assert pick is not None
    assert pick.margin == pytest.approx(total - 1.0)
    assert pick.ev_offered == pytest.approx(-(1 - 1 / total))
    assert pick.ev_fair == pytest.approx(0.0)
    assert pick.fair_odds == pytest.approx(pick.odds * total)


def test_simulate_flat_bets_known_sequence_and_risk_metrics() -> None:
    # Chronological: win at 2.0 (+1), loss (-1), loss (-1), win at 3.0 (+2).
    # Cumulative: 1, 0, -1, 1; peak starts 0, peak 1, trough -1 -> drawdown 2.
    results = (
        BetResult(odds=2.0, won=True),
        BetResult(odds=2.5, won=False),
        BetResult(odds=4.0, won=False),
        BetResult(odds=3.0, won=True),
    )

    stats = simulate_flat_bets(results)

    assert stats.bets == 4
    assert stats.wins == 2
    assert stats.total_staked == pytest.approx(4.0)
    assert stats.profit == pytest.approx(1.0)
    assert stats.hit_rate == pytest.approx(0.5)
    assert stats.average_odds == pytest.approx((2.0 + 2.5 + 4.0 + 3.0) / 4)
    assert stats.roi == pytest.approx(0.25)
    assert stats.max_drawdown == pytest.approx(2.0)
    assert stats.longest_losing_run == 2


def test_simulate_flat_bets_peak_before_losses_and_stake_scaling() -> None:
    results = (
        BetResult(odds=3.0, won=True),
        BetResult(odds=2.0, won=False),
        BetResult(odds=2.0, won=False),
        BetResult(odds=2.0, won=False),
    )

    stats = simulate_flat_bets(results, stake=2.0)

    # Profits: +4, -2, -2, -2 -> cumulative 4, 2, 0, -2; peak 4 -> dd 6.
    assert stats.total_staked == pytest.approx(8.0)
    assert stats.profit == pytest.approx(-2.0)
    assert stats.roi == pytest.approx(-0.25)
    assert stats.max_drawdown == pytest.approx(6.0)
    assert stats.longest_losing_run == 3


def test_simulate_flat_bets_empty_input_has_undefined_ratios() -> None:
    stats = simulate_flat_bets(())

    assert stats.bets == 0
    assert stats.wins == 0
    assert stats.total_staked == 0.0
    assert stats.profit == 0.0
    assert stats.hit_rate is None
    assert stats.average_odds is None
    assert stats.roi is None
    assert stats.max_drawdown == 0.0
    assert stats.longest_losing_run == 0


def test_value_helpers_validate_inputs() -> None:
    for bad in (1.0, 0.5, -2.0, math.nan, math.inf):
        with pytest.raises(InvalidOddsError):
            implied_probability(bad)
        with pytest.raises(InvalidOddsError):
            expected_value(0.5, bad)
        with pytest.raises(InvalidOddsError):
            BetResult(odds=bad, won=True)

    for bad_probability in (-0.1, 1.1, math.nan):
        with pytest.raises(ValueError, match="probability"):
            expected_value(bad_probability, 2.0)

    incomplete = Odds(None, 3.0, 4.0)
    with pytest.raises(ValueError, match="all three"):
        overround(incomplete)
    with pytest.raises(ValueError, match="all three"):
        fair_probabilities(incomplete)
    with pytest.raises(ValueError, match="margin"):
        odds_for_margin(Probabilities(0.5, 0.25, 0.25), -0.01)
    with pytest.raises(ValueError, match="positive"):
        odds_for_margin(Probabilities(0.5, 0.5, 0.0), 0.05)
    with pytest.raises(ValueError, match="below 1.0"):
        odds_for_margin(Probabilities(0.99, 0.005, 0.005), 0.05)
    with pytest.raises(ValueError, match="threshold"):
        select_value_pick(
            Probabilities(0.5, 0.25, 0.25),
            Odds(2.0, 4.0, 4.0),
            threshold=math.nan,
        )
    with pytest.raises(ValueError, match="stake"):
        simulate_flat_bets((), stake=0.0)
    with pytest.raises(ValueError, match="stake"):
        simulate_flat_bets((), stake=math.inf)
