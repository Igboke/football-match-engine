"""Pure leak-free feature builder tests."""

import math
from dataclasses import replace
from datetime import date

import pytest

from match_engine.domain.elo import EloSnapshot, Side
from match_engine.domain.errors import (
    InvalidFeatureConfigError,
    MissingEloSnapshotError,
    UnknownFeatureError,
)
from match_engine.domain.features import (
    BASELINE_FEATURE_NAMES,
    ELO_FEATURES,
    FEATURE_NAMES,
    FORM_FEATURES,
    REST_FEATURES,
    SHOTS_FEATURES,
    FeatureConfig,
    FixtureFeatureRow,
    build_feature_rows,
    build_fixture_feature_row,
    feature_index,
)
from match_engine.domain.models import Fixture, Match, Odds, Outcome, make_match_id


def _match(
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    *,
    day: int = 1,
    month: int = 8,
    year: int = 2023,
    league_code: str = "E0",
    season: str = "2023/24",
    shots_home: int | None = 5,
    shots_away: int | None = 3,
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
        shots_on_target_home=shots_home,
        shots_on_target_away=shots_away,
    )


def _snapshots(
    matches: list[Match],
    before: dict[tuple[str, Side], float] | None = None,
) -> tuple[EloSnapshot, ...]:
    overrides = before or {}
    snapshots: list[EloSnapshot] = []
    for match in matches:
        for side, team in ((Side.HOME, match.home_team), (Side.AWAY, match.away_team)):
            rating = overrides.get((match.match_id, side), 1500.0)
            snapshots.append(
                EloSnapshot(
                    match_id=match.match_id,
                    league_code=match.league_code,
                    season=match.season,
                    match_date=match.match_date,
                    team=team,
                    side=side,
                    rating_before=rating,
                    rating_after=rating,
                    rating_change=0.0,
                    matches_played=1,
                )
            )
    return tuple(snapshots)


def test_feature_schema_has_expected_groups_and_lookup() -> None:
    assert len(ELO_FEATURES) == 2
    assert len(FORM_FEATURES) == 4
    assert len(REST_FEATURES) == 2
    assert len(SHOTS_FEATURES) == 4
    assert BASELINE_FEATURE_NAMES == ELO_FEATURES + FORM_FEATURES + REST_FEATURES
    assert FEATURE_NAMES == BASELINE_FEATURE_NAMES + SHOTS_FEATURES
    assert feature_index("elo_diff") == 0
    assert feature_index("away_rest_days") == 7
    assert feature_index("home_sot_form_for5") == 8
    with pytest.raises(UnknownFeatureError):
        feature_index("does_not_exist")


def test_first_match_uses_neutral_defaults_and_elo_diff() -> None:
    match = _match("Arsenal", "Chelsea", 2, 0)
    snapshots = _snapshots(
        [match],
        {(match.match_id, Side.HOME): 1550.0, (match.match_id, Side.AWAY): 1500.0},
    )

    rows = build_feature_rows([match], snapshots)

    assert len(rows) == 1
    row = rows[0]
    assert row.match_id == match.match_id
    assert row.outcome is Outcome.HOME
    assert row.feature("elo_diff") == pytest.approx(50.0)
    assert row.feature("home_advantage") == 1.0
    for name in FORM_FEATURES:
        assert row.feature(name) == 0.0
    assert row.feature("home_rest_days") == 14.0
    assert row.feature("away_rest_days") == 14.0
    for name in SHOTS_FEATURES:
        assert row.feature(name) == 0.0


def test_outcome_labels_home_draw_away_and_class_index() -> None:
    matches = [
        _match("A", "B", 2, 0, day=1),
        _match("C", "D", 1, 1, day=2),
        _match("E", "F", 0, 4, day=3),
    ]
    rows = build_feature_rows(matches, _snapshots(matches))

    assert [row.outcome for row in rows] == [Outcome.HOME, Outcome.DRAW, Outcome.AWAY]
    assert [row.outcome.class_index for row in rows] == [0, 1, 2]


def test_form_and_rest_use_only_strictly_earlier_matches() -> None:
    first = _match("Arsenal", "Chelsea", 2, 0, day=1, shots_home=5, shots_away=2)
    second = _match("Arsenal", "Liverpool", 1, 3, day=5, shots_home=3, shots_away=6)
    third = _match("Arsenal", "Everton", 0, 0, day=10, shots_home=1, shots_away=1)
    matches = [third, second, first]
    rows = build_feature_rows(matches, _snapshots(matches))
    by_id = {row.match_id: row for row in rows}

    second_row = by_id[second.match_id]
    assert second_row.feature("home_form_gf5") == pytest.approx(2.0)
    assert second_row.feature("home_form_ga5") == pytest.approx(0.0)
    assert second_row.feature("home_rest_days") == pytest.approx(4.0)
    assert second_row.feature("home_sot_form_for5") == pytest.approx(5.0)
    assert second_row.feature("home_sot_form_against5") == pytest.approx(2.0)
    # Liverpool is a new team in this dataset.
    assert second_row.feature("away_form_gf5") == 0.0
    assert second_row.feature("away_rest_days") == 14.0

    third_row = by_id[third.match_id]
    assert third_row.feature("home_form_gf5") == pytest.approx(1.5)
    assert third_row.feature("home_form_ga5") == pytest.approx(1.5)
    assert third_row.feature("home_rest_days") == pytest.approx(5.0)
    assert third_row.feature("home_sot_form_for5") == pytest.approx(4.0)
    assert third_row.feature("home_sot_form_against5") == pytest.approx(4.0)


def test_same_day_matches_do_not_influence_each_other_and_order_is_irrelevant() -> None:
    day1_a = _match("Arsenal", "Chelsea", 2, 0, day=1)
    day1_b = _match("Liverpool", "Everton", 1, 1, day=1)
    day2_a = _match("Arsenal", "Chelsea", 0, 1, day=2)
    day2_b = _match("Liverpool", "Everton", 3, 0, day=2)
    matches = [day2_b, day1_b, day2_a, day1_a]
    snapshots = _snapshots(matches)

    rows = build_feature_rows(matches, snapshots)
    reversed_rows = build_feature_rows(list(reversed(matches)), list(reversed(snapshots)))

    assert rows == reversed_rows
    by_id = {row.match_id: row for row in rows}
    # Both day-2 fixtures see only day-1 form/rest, never each other.
    assert by_id[day2_a.match_id].feature("home_form_gf5") == pytest.approx(2.0)
    assert by_id[day2_a.match_id].feature("home_rest_days") == pytest.approx(1.0)
    assert by_id[day2_b.match_id].feature("home_form_gf5") == pytest.approx(1.0)
    assert by_id[day2_b.match_id].feature("home_rest_days") == pytest.approx(1.0)
    # Day-1 fixtures themselves have no history.
    assert by_id[day1_a.match_id].feature("home_form_gf5") == 0.0
    assert by_id[day1_a.match_id].feature("home_rest_days") == 14.0


def test_appending_future_match_does_not_change_earlier_features() -> None:
    early = [
        _match("Arsenal", "Chelsea", 2, 0, day=1),
        _match("Chelsea", "Liverpool", 1, 1, day=5),
    ]
    future = _match("Liverpool", "Arsenal", 5, 0, day=20)
    early_rows = build_feature_rows(early, _snapshots(early))
    full_rows = build_feature_rows([future, *early], _snapshots([future, *early]))

    assert full_rows[: len(early_rows)] == early_rows
    assert len(full_rows) == len(early_rows) + 1


def test_same_team_name_in_different_leagues_is_isolated() -> None:
    e0_first = _match("Inter", "Milan", 4, 0, day=1, league_code="E0")
    sp1_first = _match("Inter", "Milan", 0, 0, day=2, league_code="SP1")
    e0_second = _match("Inter", "Milan", 1, 0, day=5, league_code="E0")
    matches = [e0_first, sp1_first, e0_second]
    rows = build_feature_rows(matches, _snapshots(matches))
    by_id = {row.match_id: row for row in rows}

    assert by_id[sp1_first.match_id].feature("home_form_gf5") == 0.0
    assert by_id[sp1_first.match_id].feature("home_rest_days") == 14.0
    assert by_id[e0_second.match_id].feature("home_form_gf5") == pytest.approx(4.0)
    assert by_id[e0_second.match_id].feature("home_rest_days") == pytest.approx(4.0)


def test_form_window_keeps_only_last_n_matches_and_slots_config() -> None:
    matches = [
        _match("Arsenal", "Chelsea", 5, 0, day=1),
        _match("Arsenal", "Liverpool", 1, 1, day=3),
        _match("Arsenal", "Everton", 2, 4, day=10),
        _match("Arsenal", "Spurs", 3, 0, day=20),
    ]
    rows = build_feature_rows(
        matches,
        _snapshots(matches),
        FeatureConfig(form_window=2, rest_cap_days=5, default_rest_days=3.0),
    )
    by_id = {row.match_id: row for row in rows}

    # Day 10 sees the 5-0 and 1-1; day 20 drops the 5-0 and keeps 1-1 and 2-4.
    third = by_id[matches[2].match_id]
    assert third.feature("home_form_gf5") == pytest.approx(3.0)
    assert third.feature("home_form_ga5") == pytest.approx(0.5)
    assert third.feature("home_rest_days") == 5.0
    last = by_id[matches[3].match_id]
    assert last.feature("home_form_gf5") == pytest.approx(1.5)
    assert last.feature("home_form_ga5") == pytest.approx(2.5)
    assert last.feature("home_rest_days") == 5.0
    first = by_id[matches[0].match_id]
    assert first.feature("home_rest_days") == 3.0


def test_missing_shots_are_skipped_in_shot_means_but_goals_count() -> None:
    matches = [
        _match("Arsenal", "Chelsea", 2, 0, day=1, shots_home=None, shots_away=None),
        _match("Arsenal", "Liverpool", 1, 1, day=4, shots_home=4, shots_away=2),
    ]
    rows = build_feature_rows(matches, _snapshots(matches))

    second = rows[1]
    assert second.feature("home_form_gf5") == pytest.approx(2.0)
    assert second.feature("home_form_ga5") == pytest.approx(0.0)
    # Only the second match has shot data, so its own prior shot mean is still 0.
    assert second.feature("home_sot_form_for5") == 0.0
    third = _match("Arsenal", "Everton", 0, 0, day=8, shots_home=1, shots_away=1)
    rows_with_third = build_feature_rows([*matches, third], _snapshots([*matches, third]))
    last = rows_with_third[-1]
    assert last.feature("home_sot_form_for5") == pytest.approx(4.0)
    assert last.feature("home_sot_form_against5") == pytest.approx(2.0)


def test_feature_config_rejects_invalid_values() -> None:
    for kwargs in (
        {"form_window": 0},
        {"rest_cap_days": 0},
        {"default_rest_days": -1.0},
        {"default_rest_days": 15.0},
        {"default_rest_days": math.nan},
        {"default_rest_days": math.inf},
    ):
        with pytest.raises(InvalidFeatureConfigError):
            FeatureConfig(**kwargs)  # type: ignore[arg-type]

    custom = FeatureConfig(form_window=1, rest_cap_days=10, default_rest_days=0.0)
    assert custom.form_window == 1
    assert custom.default_rest_days == 0.0
    boundary = replace(FeatureConfig(), rest_cap_days=14, default_rest_days=14.0)
    assert boundary.default_rest_days == 14.0


def test_missing_or_incomplete_elo_snapshots_raise() -> None:
    match = _match("Arsenal", "Chelsea", 1, 0)

    with pytest.raises(MissingEloSnapshotError, match="match-engine ratings"):
        build_feature_rows([match], [])
    home_only = (_snapshots([match])[0],)
    with pytest.raises(MissingEloSnapshotError):
        build_feature_rows([match], home_only)


def test_fixture_feature_builder_replays_historical_match_features_exactly() -> None:
    matches = [
        _match("Arsenal", "Chelsea", 2, 0, day=1, shots_home=5, shots_away=2),
        _match("Liverpool", "Everton", 1, 1, day=1, shots_home=3, shots_away=4),
        _match("Arsenal", "Liverpool", 1, 3, day=2, shots_home=2, shots_away=6),
        _match("Chelsea", "Everton", 0, 2, day=4, shots_home=1, shots_away=3),
        _match("Arsenal", "Chelsea", 4, 0, day=5, shots_home=7, shots_away=1),
    ]
    before: dict[tuple[str, Side], float] = {}
    for index, match in enumerate(matches):
        before[(match.match_id, Side.HOME)] = 1600.0 + index * 7.0
        before[(match.match_id, Side.AWAY)] = 1525.0 - index * 3.0
    snapshots = _snapshots(matches, before)
    snapshot_by_key = {(snapshot.match_id, snapshot.side): snapshot for snapshot in snapshots}
    rows = build_feature_rows(matches, snapshots)

    for match, row in zip(matches, rows, strict=True):
        fixture = Fixture(
            fixture_date=match.match_date,
            league_code=match.league_code,
            home_team=match.home_team,
            away_team=match.away_team,
        )
        fixture_row = build_fixture_feature_row(
            matches,
            fixture,
            home_rating=snapshot_by_key[(match.match_id, Side.HOME)].rating_before,
            away_rating=snapshot_by_key[(match.match_id, Side.AWAY)].rating_before,
        )

        assert isinstance(fixture_row, FixtureFeatureRow)
        assert fixture_row.features == row.features
        earlier_dates = [
            other.match_date
            for other in matches
            if other.league_code == match.league_code and other.match_date < match.match_date
        ]
        assert fixture_row.data_as_of == (max(earlier_dates) if earlier_dates else None)


def test_fixture_feature_builder_excludes_same_day_future_and_other_leagues() -> None:
    past = _match("Arsenal", "Chelsea", 2, 0, day=1, shots_home=4, shots_away=1)
    same_day = _match("Arsenal", "Liverpool", 5, 0, day=5, shots_home=9, shots_away=0)
    future = _match("Arsenal", "Everton", 4, 0, day=6, shots_home=8, shots_away=1)
    other_league = _match(
        "Arsenal",
        "Chelsea",
        7,
        0,
        day=2,
        league_code="SP1",
        shots_home=10,
        shots_away=0,
    )
    fixture = Fixture(
        fixture_date=date(2023, 8, 5),
        league_code="E0",
        home_team="Arsenal",
        away_team="Liverpool",
    )

    row = build_fixture_feature_row(
        [same_day, future, other_league, past],
        fixture,
        home_rating=1620.0,
        away_rating=1510.0,
    )

    assert row.data_as_of == date(2023, 8, 1)
    assert row.feature("elo_diff") == pytest.approx(110.0)
    assert row.feature("home_form_gf5") == pytest.approx(2.0)
    assert row.feature("home_form_ga5") == 0.0
    assert row.feature("home_sot_form_for5") == pytest.approx(4.0)
    assert row.feature("home_sot_form_against5") == pytest.approx(1.0)
    assert row.feature("home_rest_days") == pytest.approx(4.0)
    # Liverpool has no earlier E0 history.
    assert row.feature("away_form_gf5") == 0.0
    assert row.feature("away_rest_days") == 14.0


def test_fixture_feature_builder_defaults_when_no_prior_history_exists() -> None:
    same_day = _match("Arsenal", "Chelsea", 2, 0, day=5)
    fixture = Fixture(
        fixture_date=date(2023, 8, 5),
        league_code="E0",
        home_team="Arsenal",
        away_team="Chelsea",
    )

    row = build_fixture_feature_row(
        [same_day],
        fixture,
        home_rating=1500.0,
        away_rating=1500.0,
        config=FeatureConfig(default_rest_days=13.0),
    )

    assert row.data_as_of is None
    assert row.feature("elo_diff") == 0.0
    assert row.feature("home_advantage") == 1.0
    for name in FORM_FEATURES:
        assert row.feature(name) == 0.0
    for name in SHOTS_FEATURES:
        assert row.feature(name) == 0.0
    assert row.feature("home_rest_days") == 13.0
    assert row.feature("away_rest_days") == 13.0
