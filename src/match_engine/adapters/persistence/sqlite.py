"""SQLite implementation of the ``MatchRepository`` port.

Uses the standard library only. Connections run in autocommit mode and
multi-statement writes are wrapped in explicit transactions, so a failed season
ingest can never leave partial rows behind.
"""

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from match_engine.adapters.persistence.migrations import MIGRATIONS
from match_engine.application.dtos import IngestRecord, IngestStatus, MatchCount
from match_engine.domain.models import League, Match, Season

_UPSERT_MATCH_SQL = """
INSERT INTO matches (
    match_id, league_code, season, match_date, home_team, away_team,
    home_goals, away_goals, odds_home, odds_draw, odds_away, odds_source,
    avg_odds_home, avg_odds_draw, avg_odds_away,
    shots_home, shots_away, shots_on_target_home, shots_on_target_away,
    ingested_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(match_id) DO UPDATE SET
    league_code = excluded.league_code,
    season = excluded.season,
    match_date = excluded.match_date,
    home_team = excluded.home_team,
    away_team = excluded.away_team,
    home_goals = excluded.home_goals,
    away_goals = excluded.away_goals,
    odds_home = excluded.odds_home,
    odds_draw = excluded.odds_draw,
    odds_away = excluded.odds_away,
    odds_source = excluded.odds_source,
    avg_odds_home = excluded.avg_odds_home,
    avg_odds_draw = excluded.avg_odds_draw,
    avg_odds_away = excluded.avg_odds_away,
    shots_home = excluded.shots_home,
    shots_away = excluded.shots_away,
    shots_on_target_home = excluded.shots_on_target_home,
    shots_on_target_away = excluded.shots_on_target_away,
    ingested_at = excluded.ingested_at
"""

_INSERT_INGEST_SQL = """
INSERT INTO ingest_log (
    league_code, season, source_url, file_sha256, byte_size, row_count,
    missing_odds_rows, status, fetched_at, error
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


@contextmanager
def _transaction(conn: sqlite3.Connection) -> Iterator[None]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except Exception:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


class SqliteMatchRepository:
    """Stores matches, leagues, seasons, and the ingest log in one SQLite file."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def migrate(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            applied = {
                int(row["version"]) for row in conn.execute("SELECT version FROM schema_migrations")
            }
            for version, statements in MIGRATIONS:
                if version in applied:
                    continue
                now = datetime.now(UTC).isoformat()
                with _transaction(conn):
                    for statement in statements:
                        conn.execute(statement)
                    conn.execute(
                        "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                        (version, now),
                    )

    def schema_version(self) -> int:
        with closing(self._connect()) as conn:
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
            ).fetchone()
            if has_table is None:
                return 0
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations"
            ).fetchone()
            return int(row["version"]) if row is not None else 0

    def get_completed_ingest(
        self,
        league_code: str,
        season: str,
        source_url: str,
        file_sha256: str,
    ) -> IngestRecord | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT * FROM ingest_log
                WHERE league_code = ? AND season = ? AND source_url = ?
                  AND file_sha256 = ? AND status = 'completed'
                ORDER BY id DESC
                LIMIT 1
                """,
                (league_code, season, source_url, file_sha256),
            ).fetchone()
        return _row_to_ingest_record(row) if row is not None else None

    def record_ingest(self, record: IngestRecord) -> None:
        with closing(self._connect()) as conn:
            self._insert_ingest(conn, record)

    def save_season(
        self,
        league: League,
        season: Season,
        matches: Sequence[Match],
        record: IngestRecord,
    ) -> None:
        ingested_at = record.fetched_at.isoformat()
        rows = [_match_to_row(match, ingested_at=ingested_at) for match in matches]
        with closing(self._connect()) as conn, _transaction(conn):
            conn.execute(
                """
                INSERT INTO leagues(code, name, country) VALUES (?, ?, ?)
                ON CONFLICT(code) DO UPDATE SET
                    name = excluded.name, country = excluded.country
                """,
                (league.code, league.name, league.country),
            )
            conn.execute(
                """
                INSERT INTO seasons(league_code, season) VALUES (?, ?)
                ON CONFLICT(league_code, season) DO NOTHING
                """,
                (league.code, season.label),
            )
            conn.executemany(_UPSERT_MATCH_SQL, rows)
            self._insert_ingest(conn, record)

    def match_counts(self) -> tuple[MatchCount, ...]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT league_code, season, COUNT(*) AS matches,
                       COALESCE(SUM(CASE
                           WHEN odds_home IS NULL OR odds_draw IS NULL OR odds_away IS NULL
                           THEN 1 ELSE 0 END), 0) AS missing_odds
                FROM matches
                GROUP BY league_code, season
                ORDER BY league_code, season
                """
            ).fetchall()
        return tuple(
            MatchCount(
                league_code=str(row["league_code"]),
                season=str(row["season"]),
                matches=int(row["matches"]),
                missing_odds=int(row["missing_odds"]),
            )
            for row in rows
        )

    def recent_ingests(self, limit: int = 20) -> tuple[IngestRecord, ...]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM ingest_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return tuple(_row_to_ingest_record(row) for row in rows)

    @staticmethod
    def _insert_ingest(conn: sqlite3.Connection, record: IngestRecord) -> None:
        conn.execute(
            _INSERT_INGEST_SQL,
            (
                record.league_code,
                record.season,
                record.source_url,
                record.file_sha256,
                record.byte_size,
                record.row_count,
                record.missing_odds_rows,
                record.status.value,
                record.fetched_at.isoformat(),
                record.error,
            ),
        )


def _match_to_row(match: Match, *, ingested_at: str) -> tuple[object, ...]:
    odds = match.odds
    average = match.average_odds
    return (
        match.match_id,
        match.league_code,
        match.season,
        match.match_date.isoformat(),
        match.home_team,
        match.away_team,
        match.home_goals,
        match.away_goals,
        odds.home,
        odds.draw,
        odds.away,
        match.odds_source,
        average.home if average is not None else None,
        average.draw if average is not None else None,
        average.away if average is not None else None,
        match.shots_home,
        match.shots_away,
        match.shots_on_target_home,
        match.shots_on_target_away,
        ingested_at,
    )


def _row_to_ingest_record(row: sqlite3.Row) -> IngestRecord:
    return IngestRecord(
        id=int(row["id"]),
        league_code=str(row["league_code"]),
        season=str(row["season"]),
        source_url=str(row["source_url"]),
        file_sha256=str(row["file_sha256"]) if row["file_sha256"] is not None else None,
        byte_size=int(row["byte_size"]),
        row_count=int(row["row_count"]),
        missing_odds_rows=int(row["missing_odds_rows"]),
        status=IngestStatus(row["status"]),
        fetched_at=datetime.fromisoformat(row["fetched_at"]),
        error=str(row["error"]) if row["error"] is not None else None,
    )
