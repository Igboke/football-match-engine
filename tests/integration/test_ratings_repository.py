"""Ratings persistence, migration, lookup, and use-case integration tests."""

import json
import sqlite3
from dataclasses import asdict, replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from match_engine.adapters.persistence.migrations import MIGRATIONS
from match_engine.adapters.persistence.sqlite import (
    SqliteMatchRepository,
    SqliteRatingsRepository,
)
from match_engine.application.dtos import IngestRecord, IngestStatus
from match_engine.application.use_cases.compute_ratings import ComputeRatingsUseCase
from match_engine.domain.elo import (
    EloConfig,
    EloSnapshot,
    Side,
    compute_elo_history,
    regress_toward_mean,
)
from match_engine.domain.models import League, Match, Odds, Season, make_match_id

E0 = League(code="E0", name="English Premier League", country="England")
SP1 = League(code="SP1", name="Spanish La Liga", country="Spain")
S2324 = Season(label="2023/24", code="2324")
S2425 = Season(label="2024/25", code="2425")
NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


class FixedClock:
    def now(self) -> datetime:
        return NOW


def _match(
    home: str,
    away: str,
    *,
    match_date: date = date(2023, 8, 12),
    league_code: str = "E0",
    season: str = "2023/24",
    home_goals: int = 2,
    away_goals: int = 1,
    odds: Odds | None = None,
    average_odds: Odds | None = None,
) -> Match:
    return Match(
        match_id=make_match_id(league_code, season, match_date, home, away),
        league_code=league_code,
        season=season,
        match_date=match_date,
        home_team=home,
        away_team=away,
        home_goals=home_goals,
        away_goals=away_goals,
        odds=odds if odds is not None else Odds(2.0, 3.4, 4.1),
        odds_source="B365",
        average_odds=average_odds,
        shots_home=12,
        shots_away=8,
        shots_on_target_home=5,
        shots_on_target_away=3,
    )


def _record(
    league_code: str = "E0",
    season: str = "2023/24",
    **overrides: object,
) -> IngestRecord:
    fields: dict[str, object] = {
        "league_code": league_code,
        "season": season,
        "source_url": f"https://example.test/{league_code}/{season}.csv",
        "file_sha256": "a" * 64,
        "byte_size": 100,
        "row_count": 1,
        "missing_odds_rows": 0,
        "status": IngestStatus.COMPLETED,
        "fetched_at": NOW,
        "error": None,
    }
    fields.update(overrides)
    return IngestRecord(**fields)  # type: ignore[arg-type]


def _create_v1_database(db_path: Path, matches: list[Match]) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        for statement in MIGRATIONS[0][1]:
            conn.execute(statement)
        conn.execute(
            "INSERT INTO schema_migrations(version, applied_at) VALUES (1, ?)",
            (NOW.isoformat(),),
        )
        conn.execute(
            "INSERT INTO leagues(code, name, country) "
            "VALUES ('E0', 'English Premier League', 'England')"
        )
        conn.execute("INSERT INTO seasons(league_code, season) VALUES ('E0', '2023/24')")
        for match in matches:
            conn.execute(
                """
                INSERT INTO matches (
                    match_id, league_code, season, match_date, home_team, away_team,
                    home_goals, away_goals, odds_home, odds_draw, odds_away, odds_source,
                    ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    match.match_id,
                    match.league_code,
                    match.season,
                    match.match_date.isoformat(),
                    match.home_team,
                    match.away_team,
                    match.home_goals,
                    match.away_goals,
                    match.odds.home,
                    match.odds.draw,
                    match.odds.away,
                    match.odds_source,
                    NOW.isoformat(),
                ),
            )
        conn.commit()
    finally:
        conn.close()


def test_migrating_v1_database_to_latest_preserves_matches_and_adds_tables(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "match_engine.db"
    legacy = _match("Arsenal", "Chelsea")
    _create_v1_database(db_path, [legacy])

    repository = SqliteMatchRepository(db_path)
    assert repository.schema_version() == 1

    repository.migrate()

    assert repository.schema_version() == 4
    loaded = repository.all_matches()
    assert len(loaded) == 1
    assert loaded[0].match_id == legacy.match_id
    assert loaded[0].home_team == "Arsenal"
    assert loaded[0].home_goals == 2
    assert loaded[0].average_odds is None

    ratings = SqliteRatingsRepository(db_path)
    assert ratings.latest_elo_run() is None
    assert ratings.elo_snapshots() == ()

    conn = sqlite3.connect(db_path)
    try:
        versions = [
            row[0] for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version")
        ]
        context_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'context_signals'"
        ).fetchone()
    finally:
        conn.close()
    assert versions == [1, 2, 3, 4]
    assert context_table is not None


def test_all_matches_round_trips_fields_and_orders_chronologically(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    repository = SqliteMatchRepository(db_path)
    repository.migrate()
    earlier = _match("Arsenal", "Chelsea", match_date=date(2023, 8, 12))
    later = _match(
        "Liverpool",
        "Everton",
        match_date=date(2023, 8, 20),
        odds=Odds(None, 3.2, None),
        average_odds=Odds(1.5, 3.2, 5.0),
    )
    sp1 = replace(
        _match(
            "Real",
            "Barca",
            match_date=date(2023, 8, 12),
            league_code="SP1",
        ),
        shots_home=None,
        shots_away=None,
        shots_on_target_home=None,
        shots_on_target_away=None,
    )

    repository.save_season(E0, S2324, [later, earlier], _record())
    repository.save_season(SP1, S2324, [sp1], _record(league_code="SP1"))

    loaded = repository.all_matches()

    assert loaded == (earlier, sp1, later)
    assert loaded[2].odds == Odds(None, 3.2, None)
    assert loaded[2].average_odds == Odds(1.5, 3.2, 5.0)
    assert loaded[1].average_odds is None
    assert loaded[1].shots_home is None


def test_replace_ratings_round_trips_snapshots_and_records_run_audit(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    matches_repo = SqliteMatchRepository(db_path)
    matches_repo.migrate()
    e0_matches = (
        _match("Arsenal", "Chelsea", match_date=date(2023, 8, 12)),
        _match(
            "Liverpool",
            "Arsenal",
            match_date=date(2023, 8, 20),
            home_goals=1,
            away_goals=1,
        ),
    )
    matches_repo.save_season(E0, S2324, e0_matches, _record())
    sp1_match = _match("Real", "Barca", match_date=date(2023, 8, 12), league_code="SP1")
    matches_repo.save_season(SP1, S2324, [sp1_match], _record(league_code="SP1"))
    all_matches = matches_repo.all_matches()
    snapshots = compute_elo_history(all_matches, EloConfig()).snapshots

    ratings = SqliteRatingsRepository(db_path)
    config_json = json.dumps({"k_factor": 20.0})
    ratings.replace_ratings(
        snapshots,
        computed_at=NOW,
        config_json=config_json,
        match_count=len(all_matches),
    )

    loaded = ratings.elo_snapshots()
    assert loaded == snapshots
    assert len(loaded) == 2 * len(all_matches)
    run = ratings.latest_elo_run()
    assert run is not None
    assert run.computed_at == NOW
    assert run.config_json == config_json
    assert run.match_count == len(all_matches)
    assert run.snapshot_count == len(snapshots)

    e0_only = ratings.elo_snapshots("E0")
    assert len(e0_only) == 4
    assert {snapshot.league_code for snapshot in e0_only} == {"E0"}
    assert ratings.elo_snapshots("XX") == ()

    later = datetime(2026, 12, 24, 13, 0, tzinfo=UTC)
    updated_snapshots = snapshots[:2]
    ratings.replace_ratings(
        updated_snapshots,
        computed_at=later,
        config_json='{"k_factor": 40.0}',
        match_count=1,
    )

    assert ratings.elo_snapshots() == updated_snapshots
    second = ratings.latest_elo_run()
    assert second is not None
    assert second.id == run.id + 1
    assert second.computed_at == later
    assert second.config_json == '{"k_factor": 40.0}'
    assert second.match_count == 1
    assert second.snapshot_count == 2

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM elo_runs").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0] == 2
    finally:
        conn.close()


def test_rating_before_is_strictly_before_date_and_league_scoped(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    repository = SqliteMatchRepository(db_path)
    repository.migrate()
    m1 = _match("Arsenal", "Chelsea", match_date=date(2023, 8, 1), home_goals=2, away_goals=0)
    m2 = _match("Arsenal", "Liverpool", match_date=date(2023, 8, 5), home_goals=1, away_goals=0)
    m3 = _match("Arsenal", "Everton", match_date=date(2023, 8, 10), home_goals=0, away_goals=1)
    sp1_match = _match(
        "Arsenal",
        "Real",
        match_date=date(2023, 8, 5),
        league_code="SP1",
        home_goals=1,
        away_goals=0,
    )
    repository.save_season(E0, S2324, [m1, m2, m3], _record())
    repository.save_season(SP1, S2324, [sp1_match], _record(league_code="SP1"))
    all_matches = repository.all_matches()
    snapshots = compute_elo_history(all_matches).snapshots
    ratings = SqliteRatingsRepository(db_path)
    ratings.replace_ratings(
        snapshots, computed_at=NOW, config_json="{}", match_count=len(all_matches)
    )

    arsenal_e0 = [
        snapshot
        for snapshot in snapshots
        if snapshot.league_code == "E0" and snapshot.team == "Arsenal"
    ]
    assert [snapshot.match_date for snapshot in arsenal_e0] == [
        date(2023, 8, 1),
        date(2023, 8, 5),
        date(2023, 8, 10),
    ]
    assert ratings.rating_before("E0", "Arsenal", date(2023, 8, 1)) is None
    assert ratings.rating_before("E0", "Arsenal", date(2023, 8, 2)) == pytest.approx(
        arsenal_e0[0].rating_after
    )
    # On the same date as a match, that match's result is NOT included (strict <).
    assert ratings.rating_before("E0", "Arsenal", date(2023, 8, 5)) == pytest.approx(
        arsenal_e0[0].rating_after
    )
    assert ratings.rating_before("E0", "Arsenal", date(2023, 8, 6)) == pytest.approx(
        arsenal_e0[1].rating_after
    )
    assert ratings.rating_before("E0", "Arsenal", date(2023, 8, 10)) == pytest.approx(
        arsenal_e0[1].rating_after
    )
    assert ratings.rating_before("E0", "Arsenal", date(2023, 8, 11)) == pytest.approx(
        arsenal_e0[2].rating_after
    )
    assert ratings.rating_before("E0", "Nobody", date(2023, 8, 11)) is None

    sp1_arsenal = next(
        snapshot
        for snapshot in snapshots
        if snapshot.league_code == "SP1" and snapshot.team == "Arsenal"
    )
    assert ratings.rating_before("SP1", "Arsenal", date(2023, 8, 5)) is None
    assert ratings.rating_before("SP1", "Arsenal", date(2023, 8, 6)) == pytest.approx(
        sp1_arsenal.rating_after
    )
    assert ratings.rating_before("E0", "Arsenal", date(2023, 8, 6)) != pytest.approx(
        sp1_arsenal.rating_after
    )


def test_replace_ratings_failure_rolls_back_atomically(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    repository = SqliteMatchRepository(db_path)
    repository.migrate()
    repository.save_season(E0, S2324, [_match("Arsenal", "Chelsea")], _record())
    snapshots = compute_elo_history(repository.all_matches()).snapshots
    ratings = SqliteRatingsRepository(db_path)
    ratings.replace_ratings(snapshots, computed_at=NOW, config_json='{"v": 1}', match_count=1)
    original_run = ratings.latest_elo_run()
    assert original_run is not None

    orphan = EloSnapshot(
        match_id="missing-match-id",
        league_code="E0",
        season="2023/24",
        match_date=date(2023, 8, 12),
        team="Ghost",
        side=Side.HOME,
        rating_before=1500.0,
        rating_after=1520.0,
        rating_change=20.0,
        matches_played=1,
    )
    with pytest.raises(sqlite3.IntegrityError):
        ratings.replace_ratings(
            [*snapshots, orphan],
            computed_at=datetime(2026, 12, 24, 13, 0, tzinfo=UTC),
            config_json='{"v": 2}',
            match_count=1,
        )

    assert ratings.elo_snapshots() == snapshots
    assert ratings.latest_elo_run() == original_run
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM elo_runs").fetchone()[0] == 1
    finally:
        conn.close()


def test_compute_ratings_use_case_with_sqlite_persists_snapshots_and_lookup(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "match_engine.db"
    repository = SqliteMatchRepository(db_path)
    repository.migrate()
    first_match = _match(
        "Arsenal",
        "Chelsea",
        match_date=date(2023, 8, 12),
        season="2023/24",
        home_goals=2,
        away_goals=0,
    )
    second_match = _match(
        "Arsenal",
        "Liverpool",
        match_date=date(2024, 8, 17),
        season="2024/25",
        home_goals=1,
        away_goals=1,
    )
    repository.save_season(E0, S2324, [first_match], _record(season="2023/24"))
    repository.save_season(E0, S2425, [second_match], _record(season="2024/25"))
    ratings_repo = SqliteRatingsRepository(db_path)
    config = EloConfig()

    report = ComputeRatingsUseCase(
        matches=repository,
        ratings=ratings_repo,
        clock=FixedClock(),
    ).run(config)

    assert report.match_count == 2
    assert report.snapshot_count == 4
    assert report.team_count == 3
    assert report.seasons_regressed == 1
    expected = compute_elo_history(repository.all_matches(), config)
    stored = ratings_repo.elo_snapshots()
    assert stored == expected.snapshots
    assert report.highest == expected.highest
    assert report.lowest == expected.lowest
    run = ratings_repo.latest_elo_run()
    assert run is not None
    assert run.match_count == 2
    assert run.snapshot_count == 4
    assert run.config_json == json.dumps(asdict(config), sort_keys=True)

    arsenal_first = stored[0]
    season_opener = next(
        snapshot
        for snapshot in stored
        if snapshot.match_date == date(2024, 8, 17) and snapshot.team == "Arsenal"
    )
    assert season_opener.rating_before == pytest.approx(
        regress_toward_mean(arsenal_first.rating_after, config)
    )
    # Date lookup returns the latest post-match rating strictly before the date.
    assert ratings_repo.rating_before("E0", "Arsenal", date(2024, 8, 17)) == pytest.approx(
        arsenal_first.rating_after
    )
    assert ratings_repo.rating_before("E0", "Arsenal", date(2024, 8, 18)) == pytest.approx(
        season_opener.rating_after
    )
