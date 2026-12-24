"""Compute ratings use case with in-memory fakes."""

import json
from dataclasses import asdict
from datetime import UTC, date, datetime

import pytest

from match_engine.application.dtos import EloRun
from match_engine.application.errors import DataNotIngestedError
from match_engine.application.use_cases.compute_ratings import ComputeRatingsUseCase
from match_engine.domain.elo import EloConfig, EloSnapshot, compute_elo_history
from match_engine.domain.models import Match, Odds, make_match_id

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


class FixedClock:
    def now(self) -> datetime:
        return NOW


def _match(
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    *,
    day: int = 1,
    league_code: str = "E0",
    season: str = "2023/24",
) -> Match:
    match_date = date(2023, 8, day)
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


class FakeMatches:
    def __init__(self, matches: tuple[Match, ...]) -> None:
        self._matches = matches
        self.calls = 0

    def all_matches(self) -> tuple[Match, ...]:
        self.calls += 1
        return self._matches


class FakeRatings:
    def __init__(self) -> None:
        self.snapshots: tuple[EloSnapshot, ...] = ()
        self.computed_at: datetime | None = None
        self.config_json: str | None = None
        self.match_count: int | None = None
        self.replace_calls = 0

    def replace_ratings(
        self,
        snapshots: tuple[EloSnapshot, ...],
        *,
        computed_at: datetime,
        config_json: str,
        match_count: int,
    ) -> None:
        self.snapshots = tuple(snapshots)
        self.computed_at = computed_at
        self.config_json = config_json
        self.match_count = match_count
        self.replace_calls += 1

    def latest_elo_run(self) -> EloRun | None:
        if self.replace_calls == 0:
            return None
        assert self.computed_at is not None
        return EloRun(
            id=self.replace_calls,
            computed_at=self.computed_at,
            config_json=self.config_json or "",
            match_count=self.match_count or 0,
            snapshot_count=len(self.snapshots),
        )

    def elo_snapshots(self, league_code: str | None = None) -> tuple[EloSnapshot, ...]:
        if league_code is None:
            return self.snapshots
        return tuple(s for s in self.snapshots if s.league_code == league_code)

    def rating_before(self, league_code: str, team: str, before: date) -> float | None:
        candidates = [
            snapshot
            for snapshot in self.snapshots
            if snapshot.league_code == league_code
            and snapshot.team == team
            and snapshot.match_date < before
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda snapshot: snapshot.match_date).rating_after


def test_empty_database_raises_and_persists_nothing() -> None:
    matches = FakeMatches(())
    ratings = FakeRatings()
    use_case = ComputeRatingsUseCase(
        matches=matches,  # type: ignore[arg-type]
        ratings=ratings,  # type: ignore[arg-type]
        clock=FixedClock(),  # type: ignore[arg-type]
    )

    with pytest.raises(DataNotIngestedError, match="match-engine ingest"):
        use_case.run()

    assert matches.calls == 1
    assert ratings.replace_calls == 0
    assert ratings.snapshots == ()


def test_default_run_persists_snapshots_and_reports_summary() -> None:
    matches = (
        _match("Arsenal", "Chelsea", 2, 0, day=1),
        _match("Liverpool", "Arsenal", 1, 1, day=5),
    )
    ratings = FakeRatings()
    use_case = ComputeRatingsUseCase(
        matches=FakeMatches(matches),  # type: ignore[arg-type]
        ratings=ratings,  # type: ignore[arg-type]
        clock=FixedClock(),  # type: ignore[arg-type]
    )

    report = use_case.run()

    assert report.config == EloConfig()
    assert report.computed_at == NOW
    assert report.match_count == 2
    assert report.snapshot_count == 4
    assert report.team_count == 3
    assert report.seasons_regressed == 0
    assert ratings.replace_calls == 1
    assert ratings.computed_at == NOW
    assert ratings.match_count == 2
    assert ratings.config_json == json.dumps(asdict(EloConfig()), sort_keys=True)
    assert ratings.snapshots == compute_elo_history(matches).snapshots
    assert report.highest is not None
    assert report.lowest is not None
    assert {rating.team for rating in report.final_ratings} == {"Arsenal", "Chelsea", "Liverpool"}


def test_custom_config_is_used_and_recorded_in_run_audit() -> None:
    matches = (_match("Arsenal", "Chelsea", 2, 0, day=1),)
    ratings = FakeRatings()
    config = EloConfig(
        k_factor=40.0,
        home_advantage=0.0,
        season_regression=0.5,
        margin_of_victory=False,
    )

    report = ComputeRatingsUseCase(
        matches=FakeMatches(matches),  # type: ignore[arg-type]
        ratings=ratings,  # type: ignore[arg-type]
        clock=FixedClock(),  # type: ignore[arg-type]
    ).run(config)

    expected = compute_elo_history(matches, config)
    assert report.config == config
    assert ratings.config_json == json.dumps(asdict(config), sort_keys=True)
    assert ratings.snapshots == expected.snapshots
    assert report.highest == expected.highest
    assert report.final_ratings == expected.final_ratings


def test_rerun_replaces_previous_snapshots_and_appends_run_audit() -> None:
    matches = (_match("Arsenal", "Chelsea", 2, 0, day=1),)
    ratings = FakeRatings()
    use_case = ComputeRatingsUseCase(
        matches=FakeMatches(matches),  # type: ignore[arg-type]
        ratings=ratings,  # type: ignore[arg-type]
        clock=FixedClock(),  # type: ignore[arg-type]
    )

    use_case.run(EloConfig(k_factor=20.0))
    first_rating = ratings.snapshots[0].rating_after
    first_json = ratings.config_json
    use_case.run(EloConfig(k_factor=40.0))

    assert ratings.replace_calls == 2
    assert len(ratings.snapshots) == 2
    assert ratings.snapshots[0].rating_after != first_rating
    assert ratings.config_json != first_json
    latest = ratings.latest_elo_run()
    assert latest is not None
    assert latest.id == 2
