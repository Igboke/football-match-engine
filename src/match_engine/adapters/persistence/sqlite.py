"""SQLite implementation of the ``MatchRepository`` port.

Uses the standard library only. Connections run in autocommit mode and
multi-statement writes are wrapped in explicit transactions, so a failed season
ingest can never leave partial rows behind.
"""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from match_engine.adapters.persistence.migrations import MIGRATIONS
from match_engine.application.dtos import EloRun, IngestRecord, IngestStatus, MatchCount
from match_engine.domain.elo import EloSnapshot, Side
from match_engine.domain.models import ContextSignal, Fixture, League, Match, Odds, Season
from match_engine.domain.prediction import Prediction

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

_INSERT_RATING_SQL = """
INSERT INTO ratings (
    match_id, team, side, league_code, season, match_date,
    rating_before, rating_after, rating_change, matches_played
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_ELO_SNAPSHOT_COLUMNS = """
match_id, team, side, league_code, season, match_date,
rating_before, rating_after, rating_change, matches_played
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


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


class SqliteMatchRepository:
    """Stores matches, leagues, seasons, and the ingest log in one SQLite file."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        return _connect(self._db_path)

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

    def all_matches(self) -> tuple[Match, ...]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT * FROM matches
                ORDER BY match_date, league_code, match_id
                """
            ).fetchall()
        return tuple(_row_to_match(row) for row in rows)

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


class SqliteRatingsRepository:
    """Stores Elo snapshots and computation audit rows in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def replace_ratings(
        self,
        snapshots: Sequence[EloSnapshot],
        *,
        computed_at: datetime,
        config_json: str,
        match_count: int,
    ) -> None:
        rows = [
            (
                snapshot.match_id,
                snapshot.team,
                snapshot.side.value,
                snapshot.league_code,
                snapshot.season,
                snapshot.match_date.isoformat(),
                snapshot.rating_before,
                snapshot.rating_after,
                snapshot.rating_change,
                snapshot.matches_played,
            )
            for snapshot in snapshots
        ]
        with closing(_connect(self._db_path)) as conn, _transaction(conn):
            conn.execute("DELETE FROM ratings")
            conn.executemany(_INSERT_RATING_SQL, rows)
            conn.execute(
                """
                INSERT INTO elo_runs(computed_at, config_json, match_count, snapshot_count)
                VALUES (?, ?, ?, ?)
                """,
                (computed_at.isoformat(), config_json, match_count, len(snapshots)),
            )

    def latest_elo_run(self) -> EloRun | None:
        with closing(_connect(self._db_path)) as conn:
            row = conn.execute("SELECT * FROM elo_runs ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return None
        return EloRun(
            id=int(row["id"]),
            computed_at=datetime.fromisoformat(row["computed_at"]),
            config_json=str(row["config_json"]),
            match_count=int(row["match_count"]),
            snapshot_count=int(row["snapshot_count"]),
        )

    def elo_snapshots(self, league_code: str | None = None) -> tuple[EloSnapshot, ...]:
        with closing(_connect(self._db_path)) as conn:
            rows = conn.execute(
                f"""
                SELECT {_ELO_SNAPSHOT_COLUMNS}
                FROM ratings
                WHERE (? IS NULL OR league_code = ?)
                ORDER BY match_date, league_code, match_id,
                         CASE side WHEN 'home' THEN 0 ELSE 1 END
                """,
                (league_code, league_code),
            ).fetchall()
        return tuple(_row_to_snapshot(row) for row in rows)

    def rating_before(self, league_code: str, team: str, before: date) -> float | None:
        with closing(_connect(self._db_path)) as conn:
            row = conn.execute(
                """
                SELECT rating_after FROM ratings
                WHERE league_code = ? AND team = ? AND match_date < ?
                ORDER BY match_date DESC, rowid DESC
                LIMIT 1
                """,
                (league_code, team, before.isoformat()),
            ).fetchone()
        return float(row["rating_after"]) if row is not None else None


class SqliteContextSignalRepository:
    """Caches validated research signals keyed by fixture+news content hash."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def get(self, content_hash: str) -> ContextSignal | None:
        with closing(_connect(self._db_path)) as conn:
            row = conn.execute(
                "SELECT * FROM context_signals WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
        return _row_to_context_signal(row) if row is not None else None

    def save(self, fixture: Fixture, signal: ContextSignal) -> None:
        cached_at = datetime.now(UTC).isoformat()
        with closing(_connect(self._db_path)) as conn, _transaction(conn):
            conn.execute(
                """
                INSERT INTO context_signals (
                    content_hash, fixture_date, league_code, home_team, away_team,
                    home_score, away_score, reasoning, source, model, created_at, cached_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(content_hash) DO NOTHING
                """,
                (
                    signal.content_hash,
                    fixture.fixture_date.isoformat(),
                    fixture.league_code,
                    fixture.home_team,
                    fixture.away_team,
                    signal.home_score,
                    signal.away_score,
                    signal.reasoning,
                    signal.source,
                    signal.model,
                    signal.created_at.isoformat(),
                    cached_at,
                ),
            )


class SqlitePredictionRepository:
    """Append-only persistence for completed prediction rows (schema v4)."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def save(self, predictions: Sequence[Prediction]) -> None:
        rows = [_prediction_to_row(prediction) for prediction in predictions]
        with closing(_connect(self._db_path)) as conn, _transaction(conn):
            conn.executemany(_INSERT_PREDICTION_SQL, rows)


_INSERT_PREDICTION_SQL = """
INSERT INTO predictions (
    predicted_at, fixture_date, league_code, home_team, away_team,
    model_run_id, model_git_sha,
    base_home, base_draw, base_away, final_home, final_draw, final_away,
    predicted_outcome, confidence_tier,
    context_home_score, context_away_score, context_reasoning,
    context_source, context_model, context_created_at,
    context_content_hash, context_cache_hit,
    log_odds_shift, provisional, provisional_reasons,
    data_as_of, what_would_change_this
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _prediction_to_row(prediction: Prediction) -> tuple[object, ...]:
    fixture = prediction.fixture
    signal = prediction.context_signal
    base = prediction.base_probabilities
    final = prediction.final_probabilities
    return (
        prediction.predicted_at.isoformat(),
        fixture.fixture_date.isoformat(),
        fixture.league_code,
        fixture.home_team,
        fixture.away_team,
        prediction.model_run_id,
        prediction.model_git_sha,
        base.home,
        base.draw,
        base.away,
        final.home,
        final.draw,
        final.away,
        prediction.predicted_outcome.value,
        prediction.confidence_tier.value,
        signal.home_score,
        signal.away_score,
        signal.reasoning,
        signal.source,
        signal.model,
        signal.created_at.isoformat(),
        signal.content_hash,
        1 if prediction.context_cache_hit else 0,
        prediction.log_odds_shift,
        1 if prediction.provisional else 0,
        json.dumps(list(prediction.provisional_reasons)),
        prediction.data_as_of.isoformat() if prediction.data_as_of is not None else None,
        prediction.what_would_change_this,
    )


def _row_to_context_signal(row: sqlite3.Row) -> ContextSignal:
    return ContextSignal(
        home_score=int(row["home_score"]),
        away_score=int(row["away_score"]),
        reasoning=str(row["reasoning"]),
        source=str(row["source"]),
        model=str(row["model"]),
        created_at=datetime.fromisoformat(str(row["created_at"])),
        content_hash=str(row["content_hash"]),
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


def _row_to_match(row: sqlite3.Row) -> Match:
    avg_home = _optional_float(row["avg_odds_home"])
    avg_draw = _optional_float(row["avg_odds_draw"])
    avg_away = _optional_float(row["avg_odds_away"])
    average = (
        Odds(avg_home, avg_draw, avg_away)
        if avg_home is not None or avg_draw is not None or avg_away is not None
        else None
    )
    return Match(
        match_id=str(row["match_id"]),
        league_code=str(row["league_code"]),
        season=str(row["season"]),
        match_date=date.fromisoformat(str(row["match_date"])),
        home_team=str(row["home_team"]),
        away_team=str(row["away_team"]),
        home_goals=int(row["home_goals"]),
        away_goals=int(row["away_goals"]),
        odds=Odds(
            home=_optional_float(row["odds_home"]),
            draw=_optional_float(row["odds_draw"]),
            away=_optional_float(row["odds_away"]),
        ),
        odds_source=str(row["odds_source"]),
        average_odds=average,
        shots_home=_optional_int(row["shots_home"]),
        shots_away=_optional_int(row["shots_away"]),
        shots_on_target_home=_optional_int(row["shots_on_target_home"]),
        shots_on_target_away=_optional_int(row["shots_on_target_away"]),
    )


def _row_to_snapshot(row: sqlite3.Row) -> EloSnapshot:
    return EloSnapshot(
        match_id=str(row["match_id"]),
        league_code=str(row["league_code"]),
        season=str(row["season"]),
        match_date=date.fromisoformat(str(row["match_date"])),
        team=str(row["team"]),
        side=Side(str(row["side"])),
        rating_before=float(row["rating_before"]),
        rating_after=float(row["rating_after"]),
        rating_change=float(row["rating_change"]),
        matches_played=int(row["matches_played"]),
    )


def _optional_float(value: Any) -> float | None:
    return float(value) if value is not None else None


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None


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
