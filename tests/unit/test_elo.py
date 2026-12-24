"""Pure Elo engine tests: formulas, invariants, and leak-free chronology."""

import math
from dataclasses import replace
from datetime import date

import pytest

from match_engine.domain.elo import (
    EloConfig,
    Side,
    compute_elo_history,
    expected_home_score,
    margin_of_victory_multiplier,
    regress_toward_mean,
    update_ratings,
)
from match_engine.domain.errors import InvalidEloConfigError
from match_engine.domain.models import Match, Odds, make_match_id


def _match(
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    *,
    day: int = 1,
    month: int = 8,
    year: int = 2023,
    season: str = "2023/24",
    league_code: str = "E0",
) -> Match:
    match_date = date(year, month, day)
    return Match(
        match_id=make_match_id(league_code, season, match_date, home, away),
        league_code=league_code,
        season=season,
        match_date=match_date,
        home_team=home,
        away_team=away,
        home_goals=home_goals,
        away_goals=away_goals,
        odds=Odds(2.0, 3.4, 4.1),
        odds_source="B365",
    )


def test_expected_score_neutral_equal_is_half_and_symmetric() -> None:
    neutral = replace(EloConfig(), home_advantage=0.0)

    assert expected_home_score(1500.0, 1500.0, neutral) == pytest.approx(0.5)
    assert expected_home_score(1700.0, 1400.0, neutral) == pytest.approx(
        1.0 - expected_home_score(1400.0, 1700.0, neutral)
    )
    assert expected_home_score(1600.0, 1500.0, neutral) > 0.5
    assert expected_home_score(1500.0, 1600.0, neutral) < 0.5
    assert expected_home_score(1600.0, 1500.0, neutral) > expected_home_score(
        1550.0, 1500.0, neutral
    )


def test_home_advantage_raises_home_expectation() -> None:
    cfg = EloConfig(home_advantage=60.0)

    assert expected_home_score(1500.0, 1500.0, cfg) > 0.5
    assert expected_home_score(1500.0, 1500.0, cfg) == pytest.approx(
        1.0 / (1.0 + 10.0 ** (-60.0 / 400.0))
    )


def test_expected_score_clamps_extreme_gaps_without_overflow() -> None:
    cfg = replace(EloConfig(), home_advantage=0.0)

    assert expected_home_score(10_000_000.0, 0.0, cfg) == pytest.approx(1.0)
    assert expected_home_score(0.0, 10_000_000.0, cfg) == pytest.approx(0.0, abs=1e-20)


def test_rating_update_matches_formula_without_mov() -> None:
    cfg = replace(EloConfig(), margin_of_victory=False, home_advantage=60.0)
    expected = 1.0 / (1.0 + 10.0 ** (-60.0 / 400.0))

    update = update_ratings(1500.0, 1500.0, 2, 1, cfg)

    assert update.expected_home == pytest.approx(expected)
    assert update.multiplier == 1.0
    assert update.home_change == pytest.approx(cfg.k_factor * (1.0 - expected))
    assert update.home_rating == pytest.approx(1500.0 + update.home_change)
    assert update.away_rating == pytest.approx(1500.0 - update.home_change)


def test_win_moves_points_from_loser_to_winner_zero_sum() -> None:
    cfg = EloConfig()

    home_win = update_ratings(1500.0, 1500.0, 3, 0, cfg)
    assert home_win.home_rating > 1500.0 > home_win.away_rating
    assert home_win.home_change > 0 > home_win.away_change
    assert home_win.home_change + home_win.away_change == pytest.approx(0.0, abs=1e-12)
    assert (home_win.home_rating - 1500.0) + (home_win.away_rating - 1500.0) == pytest.approx(
        0.0, abs=1e-12
    )

    away_win = update_ratings(1500.0, 1500.0, 0, 2, cfg)
    assert away_win.away_rating > 1500.0 > away_win.home_rating
    assert away_win.home_change < 0
    assert away_win.away_change > 0
    assert away_win.home_change + away_win.away_change == pytest.approx(0.0, abs=1e-12)

    neutral_draw = update_ratings(1500.0, 1500.0, 1, 1, replace(cfg, home_advantage=0.0))
    assert neutral_draw.home_change == pytest.approx(0.0, abs=1e-12)
    assert neutral_draw.home_rating == pytest.approx(1500.0)
    assert neutral_draw.away_rating == pytest.approx(1500.0)


def test_draw_moves_points_from_expected_favourite_to_underdog() -> None:
    cfg = EloConfig(home_advantage=60.0)

    home_favourite_draw = update_ratings(1500.0, 1500.0, 1, 1, cfg)
    assert home_favourite_draw.home_change < 0
    assert home_favourite_draw.away_change > 0
    assert home_favourite_draw.home_rating < 1500.0 < home_favourite_draw.away_rating

    away_favourite_draw = update_ratings(1500.0, 1800.0, 0, 0, cfg)
    assert away_favourite_draw.away_change < 0
    assert away_favourite_draw.home_change > 0


def test_k_factor_scales_change_linearly_and_zero_k_freezes() -> None:
    low = update_ratings(1500.0, 1500.0, 2, 1, EloConfig(k_factor=20.0))
    high = update_ratings(1500.0, 1500.0, 2, 1, EloConfig(k_factor=40.0))
    assert high.home_change == pytest.approx(2.0 * low.home_change)

    frozen = update_ratings(1500.0, 1500.0, 2, 1, EloConfig(k_factor=0.0))
    assert frozen.home_rating == 1500.0
    assert frozen.away_rating == 1500.0


def test_mov_disabled_and_draws_use_multiplier_one() -> None:
    disabled = EloConfig(margin_of_victory=False)
    assert margin_of_victory_multiplier(5, 0, 1500.0, 1500.0, disabled) == 1.0

    enabled = EloConfig()
    assert margin_of_victory_multiplier(2, 2, 1500.0, 1500.0, enabled) == 1.0


def test_mov_grows_with_goal_margin_and_upsets() -> None:
    cfg = EloConfig()

    narrow = margin_of_victory_multiplier(2, 1, 1500.0, 1500.0, cfg)
    big = margin_of_victory_multiplier(5, 0, 1500.0, 1500.0, cfg)
    assert narrow == pytest.approx(math.log(2.0))
    assert big > 1.0
    assert big > narrow

    underdog_win = margin_of_victory_multiplier(2, 1, 1400.0, 1700.0, cfg)
    favourite_win = margin_of_victory_multiplier(2, 1, 1700.0, 1400.0, cfg)
    assert underdog_win > favourite_win
    # Away winner uses winner=away, loser=home symmetrically.
    assert margin_of_victory_multiplier(1, 2, 1700.0, 1400.0, cfg) == pytest.approx(underdog_win)


def test_mov_dampener_has_floor() -> None:
    cfg = EloConfig()

    # Winner rating far below loser: raw denominator (2.2 - 9.8) is floored at 0.5.
    multiplier = margin_of_victory_multiplier(1, 0, 0.0, 10_000.0, cfg)

    assert multiplier == pytest.approx(math.log(2.0) * 2.2 / 0.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_factor": -1.0},
        {"season_regression": -0.01},
        {"season_regression": 1.01},
        {"scale": 0.0},
        {"scale": -400.0},
        {"initial_rating": float("nan")},
        {"k_factor": float("inf")},
        {"home_advantage": float("-inf")},
    ],
)
def test_invalid_config_is_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(InvalidEloConfigError):
        EloConfig(**kwargs)  # type: ignore[arg-type]


def test_config_boundaries_are_accepted() -> None:
    cfg = EloConfig(k_factor=0.0, season_regression=0.0)
    assert cfg.k_factor == 0.0
    assert cfg.season_regression == 0.0
    assert EloConfig(season_regression=1.0).season_regression == 1.0
    assert EloConfig(scale=1.0).scale == 1.0


def test_regress_toward_mean_pulls_by_fraction() -> None:
    cfg = EloConfig(initial_rating=1500.0, season_regression=0.25)

    assert regress_toward_mean(1700.0, cfg) == pytest.approx(1650.0)
    assert regress_toward_mean(1300.0, cfg) == pytest.approx(1350.0)
    assert regress_toward_mean(1500.0, cfg) == pytest.approx(1500.0)
    assert regress_toward_mean(1700.0, EloConfig(season_regression=0.0)) == pytest.approx(1700.0)
    assert regress_toward_mean(1700.0, EloConfig(season_regression=1.0)) == pytest.approx(1500.0)


def test_empty_history_has_no_snapshots() -> None:
    history = compute_elo_history([])

    assert history.snapshots == ()
    assert history.final_ratings == ()
    assert history.seasons_regressed == 0
    assert history.highest is None
    assert history.lowest is None


def test_single_match_creates_two_snapshots() -> None:
    match = _match("Arsenal", "Chelsea", 2, 0, day=12)

    history = compute_elo_history([match])

    assert len(history.snapshots) == 2
    home, away = history.snapshots
    assert (home.team, home.side) == ("Arsenal", Side.HOME)
    assert (away.team, away.side) == ("Chelsea", Side.AWAY)
    assert home.rating_before == 1500.0
    assert away.rating_before == 1500.0
    assert home.rating_after > 1500.0 > away.rating_after
    assert home.rating_change == pytest.approx(-away.rating_change)
    assert home.rating_change + away.rating_change == pytest.approx(0.0, abs=1e-12)
    assert home.rating_after == pytest.approx(home.rating_before + home.rating_change)
    assert away.rating_after == pytest.approx(away.rating_before + away.rating_change)
    assert home.matches_played == away.matches_played == 1
    assert home.match_id == away.match_id == match.match_id
    assert home.match_date == match.match_date
    assert (home.league_code, home.season) == ("E0", "2023/24")
    assert history.seasons_regressed == 0
    assert history.highest == home
    assert history.lowest == away


def test_final_ratings_equal_last_snapshots_and_are_sorted() -> None:
    matches = [
        _match("Arsenal", "Chelsea", 2, 0, day=1),
        _match("Chelsea", "Liverpool", 1, 1, day=5),
    ]

    history = compute_elo_history(matches)

    assert [rating.league_code for rating in history.final_ratings] == ["E0"] * 3
    assert [rating.team for rating in history.final_ratings] == ["Arsenal", "Chelsea", "Liverpool"]
    by_team = {rating.team: rating for rating in history.final_ratings}
    last_after = {snapshot.team: snapshot.rating_after for snapshot in history.snapshots}
    for team, rating in by_team.items():
        assert rating.rating == pytest.approx(last_after[team])
    assert by_team["Arsenal"].matches_played == 1
    assert by_team["Chelsea"].matches_played == 2
    assert by_team["Liverpool"].matches_played == 1
    assert history.highest is not None
    assert history.lowest is not None
    assert history.highest.rating_after == max(s.rating_after for s in history.snapshots)
    assert history.lowest.rating_after == min(s.rating_after for s in history.snapshots)


def test_team_rating_rolls_forward_between_matches() -> None:
    first = _match("Arsenal", "Chelsea", 2, 0, day=1)
    second = _match("Arsenal", "Liverpool", 1, 3, day=8)

    history = compute_elo_history([first, second])

    home_first, away_first, home_second, away_second = history.snapshots
    assert home_second.team == "Arsenal"
    assert home_second.rating_before == pytest.approx(home_first.rating_after)
    assert home_second.matches_played == 2
    assert home_second.rating_after < home_second.rating_before  # lost to Liverpool
    assert away_first.team == "Chelsea"
    assert away_second.team == "Liverpool"
    assert away_second.rating_before == 1500.0


def test_input_order_does_not_change_snapshots_or_final_ratings() -> None:
    matches = [
        _match("Arsenal", "Chelsea", 2, 0, day=1),
        _match("Liverpool", "Arsenal", 1, 1, day=4),
        _match("Chelsea", "Liverpool", 0, 3, day=7),
    ]

    ordered = compute_elo_history(matches)
    shuffled = compute_elo_history([matches[2], matches[0], matches[1]])
    reversed_order = compute_elo_history(list(reversed(matches)))

    assert shuffled == ordered
    assert reversed_order == ordered


def test_same_day_matches_order_by_league_then_match_id() -> None:
    e0_b = _match("B", "C", 1, 0, day=1)
    e0_a = _match("A", "B", 1, 0, day=1)
    sp1 = _match("A", "B", 1, 0, day=1, league_code="SP1")
    matches = [e0_b, sp1, e0_a]
    expected_order = sorted(
        matches, key=lambda match: (match.match_date, match.league_code, match.match_id)
    )

    history = compute_elo_history(matches)

    assert [snapshot.match_id for snapshot in history.snapshots[::2]] == [
        match.match_id for match in expected_order
    ]
    assert [snapshot.league_code for snapshot in history.snapshots[::2]] == ["E0", "E0", "SP1"]


def test_future_matches_do_not_change_earlier_snapshots() -> None:
    early = [
        _match("Arsenal", "Chelsea", 2, 0, day=1),
        _match("Chelsea", "Liverpool", 1, 1, day=3),
    ]
    future = _match("Liverpool", "Arsenal", 5, 0, day=10)

    prefix_history = compute_elo_history(early)
    full_history = compute_elo_history([future, *early])

    assert full_history.snapshots[: len(prefix_history.snapshots)] == prefix_history.snapshots
    assert len(full_history.snapshots) == len(prefix_history.snapshots) + 2


def test_truncated_replay_matches_prefix_snapshots_and_carried_ratings() -> None:
    matches = [
        _match("Arsenal", "Chelsea", 2, 0, day=1),
        _match("Chelsea", "Liverpool", 2, 2, day=5),
        _match("Liverpool", "Arsenal", 0, 1, day=9),
    ]
    full = compute_elo_history(matches)

    for count in range(len(matches) + 1):
        prefix = compute_elo_history(matches[:count])
        assert prefix.snapshots == full.snapshots[: 2 * count]

    for index in range(1, len(matches)):
        prefix_final = {
            rating.team: rating.rating
            for rating in compute_elo_history(matches[:index]).final_ratings
        }
        next_home = full.snapshots[2 * index]
        next_away = full.snapshots[2 * index + 1]
        assert next_home.rating_before == pytest.approx(
            prefix_final.get(next_home.team, EloConfig().initial_rating)
        )
        assert next_away.rating_before == pytest.approx(
            prefix_final.get(next_away.team, EloConfig().initial_rating)
        )


def test_season_boundary_regresses_only_that_league_once_per_transition() -> None:
    cfg = EloConfig()
    e0_first = _match("Arsenal", "Chelsea", 3, 0, day=1, season="2023/24")
    sp1_first = _match("Real", "Barca", 2, 0, day=2, season="2023/24", league_code="SP1")
    e0_next = _match("Arsenal", "Liverpool", 1, 0, day=3, season="2024/25")
    sp1_next = _match("Real", "Sevilla", 1, 1, day=4, season="2023/24", league_code="SP1")
    e0_chelsea = _match("Chelsea", "Everton", 2, 0, day=5, season="2024/25")
    matches = [e0_first, sp1_first, e0_next, sp1_next, e0_chelsea]

    history = compute_elo_history(matches, cfg)

    arsenal_after_first = history.snapshots[0].rating_after
    arsenal_new_season = history.snapshots[4]
    assert arsenal_new_season.team == "Arsenal"
    assert arsenal_new_season.rating_before == pytest.approx(
        regress_toward_mean(arsenal_after_first, cfg)
    )
    assert not math.isclose(arsenal_new_season.rating_before, arsenal_after_first)

    chelsea_first = history.snapshots[1].rating_after
    chelsea_new_season = history.snapshots[8]
    assert chelsea_new_season.team == "Chelsea"
    assert chelsea_new_season.rating_before == pytest.approx(
        regress_toward_mean(chelsea_first, cfg)
    )

    # E0's season boundary did not touch SP1; SP1's later 2023/24 match rolls forward.
    real_first = history.snapshots[2].rating_after
    real_next = history.snapshots[6]
    assert real_next.team == "Real"
    assert real_next.rating_before == pytest.approx(real_first)

    # One transition per league only, even after two E0 matches in the new season.
    assert history.seasons_regressed == 1


def test_new_teams_start_at_initial_rating_and_leagues_are_isolated() -> None:
    e0_first = _match("Inter", "Milan", 2, 0, day=1)
    sp1_first = _match("Inter", "Milan", 0, 0, day=2, league_code="SP1")
    e0_second = _match("Arsenal", "Inter", 1, 1, day=3)
    matches = [e0_first, sp1_first, e0_second]

    history = compute_elo_history(matches)

    sp1_home = history.snapshots[2]
    assert (sp1_home.league_code, sp1_home.team) == ("SP1", "Inter")
    assert sp1_home.rating_before == 1500.0
    arsenal = history.snapshots[4]
    assert (arsenal.team, arsenal.rating_before) == ("Arsenal", 1500.0)
    inter_again = history.snapshots[5]
    assert (inter_again.team, inter_again.league_code) == ("Inter", "E0")
    assert inter_again.rating_before == pytest.approx(history.snapshots[0].rating_after)
    final = {(rating.league_code, rating.team): rating for rating in history.final_ratings}
    assert ("SP1", "Inter") in final
    assert ("E0", "Inter") in final
