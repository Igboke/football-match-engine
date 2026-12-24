"""SQLite repository integration tests on a temporary database file."""

import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

from match_engine.adapters.persistence.sqlite import SqliteMatchRepository
from match_engine.application.dtos import IngestRecord, IngestStatus, MatchCount
from match_engine.domain.models import League, Match, Odds, Season, make_match_id

E0 = League(code="E0", name="English Premier League", country="England")
S2324 = Season(label="2023/24", code="2324")
NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


def _match(
    home: str = "Arsenal",
    away: str = "Chelsea",
    *,
    match_date: date = date(2023, 8, 12),
    home_goals: int = 2,
    away_goals: int = 1,
    odds: Odds | None = None,
    average_odds: Odds | None = None,
) -> Match:
    return Match(
        match_id=make_match_id("E0", "2023/24", match_date, home, away),
        league_code="E0",
        season="2023/24",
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


def _record(**overrides: object) -> IngestRecord:
    fields: dict[str, object] = {
        "league_code": "E0",
        "season": "2023/24",
        "source_url": "https://example.test/mmz4281/2324/E0.csv",
        "file_sha256": "a" * 64,
        "byte_size": 1234,
        "row_count": 2,
        "missing_odds_rows": 1,
        "status": IngestStatus.COMPLETED,
        "fetched_at": NOW,
        "error": None,
    }
    fields.update(overrides)
    return IngestRecord(**fields)  # type: ignore[arg-type]


def _fetch_rows(db_path: Path, query: str) -> list[sqlite3.Row]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(query).fetchall()
    finally:
        conn.close()


def test_migration_is_versioned_and_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "dir" / "match_engine.db"
    repository = SqliteMatchRepository(db_path)

    assert repository.schema_version() == 0
    repository.migrate()
    assert repository.schema_version() == 4
    repository.migrate()
    assert repository.schema_version() == 4

    applied = _fetch_rows(db_path, "SELECT version FROM schema_migrations")
    assert [row["version"] for row in applied] == [1, 2, 3, 4]


def test_save_season_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    repository = SqliteMatchRepository(db_path)
    repository.migrate()
    complete = _match()
    missing_odds = _match(
        home="Liverpool",
        away="Everton",
        odds=Odds(None, 3.2, None),
        average_odds=Odds(1.5, 3.2, 5.0),
    )
    record = _record()

    repository.save_season(E0, S2324, [complete, missing_odds], record)

    assert repository.match_counts() == (
        MatchCount(league_code="E0", season="2023/24", matches=2, missing_odds=1),
    )
    loaded = repository.get_completed_ingest("E0", "2023/24", record.source_url, "a" * 64)
    assert loaded is not None
    assert loaded.id is not None
    assert loaded.league_code == "E0"
    assert loaded.season == "2023/24"
    assert loaded.source_url == record.source_url
    assert loaded.file_sha256 == "a" * 64
    assert loaded.byte_size == 1234
    assert loaded.row_count == 2
    assert loaded.missing_odds_rows == 1
    assert loaded.status is IngestStatus.COMPLETED
    assert loaded.fetched_at == NOW
    assert loaded.error is None

    stored = _fetch_rows(db_path, "SELECT * FROM matches ORDER BY home_team")
    assert len(stored) == 2
    arsenal = stored[0]
    assert arsenal["match_date"] == "2023-08-12"
    assert (arsenal["odds_home"], arsenal["odds_draw"], arsenal["odds_away"]) == (2.0, 3.4, 4.1)
    assert arsenal["odds_source"] == "B365"
    assert (arsenal["shots_home"], arsenal["shots_on_target_away"]) == (12, 3)
    assert arsenal["ingested_at"] == NOW.isoformat()
    liverpool = stored[1]
    assert liverpool["odds_home"] is None
    assert liverpool["avg_odds_home"] == 1.5

    leagues = _fetch_rows(db_path, "SELECT * FROM leagues")
    seasons = _fetch_rows(db_path, "SELECT * FROM seasons")
    assert [(row["code"], row["name"]) for row in leagues] == [("E0", "English Premier League")]
    assert [(row["league_code"], row["season"]) for row in seasons] == [("E0", "2023/24")]


def test_save_season_is_idempotent_and_updates_changed_values(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    repository = SqliteMatchRepository(db_path)
    repository.migrate()
    first = _match(odds=Odds(2.0, 3.4, 4.1))
    repository.save_season(E0, S2324, [first], _record())
    repository.save_season(E0, S2324, [first], _record(file_sha256="b" * 64))

    assert repository.match_counts() == (
        MatchCount(league_code="E0", season="2023/24", matches=1, missing_odds=0),
    )
    log_rows = _fetch_rows(db_path, "SELECT * FROM ingest_log ORDER BY id")
    assert [row["file_sha256"] for row in log_rows] == ["a" * 64, "b" * 64]
    assert len(_fetch_rows(db_path, "SELECT * FROM leagues")) == 1
    assert len(_fetch_rows(db_path, "SELECT * FROM seasons")) == 1

    corrected = _match(odds=Odds(1.9, 3.6, 4.5))
    repository.save_season(E0, S2324, [corrected], _record(file_sha256="c" * 64))

    stored = _fetch_rows(db_path, "SELECT * FROM matches")
    assert len(stored) == 1
    assert (stored[0]["odds_home"], stored[0]["odds_away"]) == (1.9, 4.5)


def test_failed_records_are_logged_but_never_count_as_completed(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    repository = SqliteMatchRepository(db_path)
    repository.migrate()
    completed = _record()
    repository.save_season(E0, S2324, [_match()], completed)
    failed = _record(
        season="2024/25",
        file_sha256="a" * 64,
        row_count=0,
        missing_odds_rows=0,
        status=IngestStatus.FAILED,
        fetched_at=datetime(2026, 12, 24, 13, 0, tzinfo=UTC),
        error="HTTP 503",
    )
    repository.record_ingest(failed)

    assert repository.get_completed_ingest("E0", "2024/25", failed.source_url, "a" * 64) is None
    recent = repository.recent_ingests(limit=10)
    assert [record.season for record in recent] == ["2024/25", "2023/24"]
    assert recent[0].status is IngestStatus.FAILED
    assert recent[0].error == "HTTP 503"
    assert recent[0].file_sha256 == "a" * 64


def test_data_persists_across_repository_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    first = SqliteMatchRepository(db_path)
    first.migrate()
    first.save_season(E0, S2324, [_match()], _record())

    second = SqliteMatchRepository(db_path)

    assert second.schema_version() == 4
    assert second.match_counts()[0].matches == 1
    assert len(second.recent_ingests()) == 1


def test_recent_ingests_respects_limit_and_orders_newest_first(tmp_path: Path) -> None:
    repository = SqliteMatchRepository(tmp_path / "match_engine.db")
    repository.migrate()
    for index in range(3):
        repository.record_ingest(
            _record(
                season=f"202{index}/2{index + 1}",
                file_sha256=f"{index}" * 64,
                status=IngestStatus.FAILED,
                error=f"failure {index}",
            )
        )

    recent = repository.recent_ingests(limit=2)

    assert [record.error for record in recent] == ["failure 2", "failure 1"]
