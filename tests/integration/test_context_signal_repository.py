"""SQLite context signal cache repository tests (schema v3, migrated to v4)."""

import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from match_engine.adapters.persistence.sqlite import (
    SqliteContextSignalRepository,
    SqliteMatchRepository,
)
from match_engine.domain.models import ContextSignal, Fixture

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
FIXTURE = Fixture(
    fixture_date=date(2026, 12, 26),
    league_code="E0",
    home_team="Arsenal",
    away_team="Chelsea",
)


def _signal(content_hash: str = "a" * 64) -> ContextSignal:
    return ContextSignal(
        home_score=2,
        away_score=-1,
        reasoning="Home striker returns while away defender is suspended.",
        source="gemini",
        model="gemini-2.5-flash",
        created_at=NOW,
        content_hash=content_hash,
    )


def test_migrate_creates_context_signals_table(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    repository = SqliteMatchRepository(db_path)
    repository.migrate()

    assert repository.schema_version() == 4
    conn = sqlite3.connect(db_path)
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(context_signals)").fetchall()}
        index = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' "
            "AND name = 'idx_context_signals_fixture'"
        ).fetchone()
    finally:
        conn.close()
    assert columns == {
        "content_hash",
        "fixture_date",
        "league_code",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "reasoning",
        "source",
        "model",
        "created_at",
        "cached_at",
    }
    assert index is not None


def test_save_and_get_round_trip_preserves_signal(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    SqliteMatchRepository(db_path).migrate()
    repository = SqliteContextSignalRepository(db_path)
    signal = _signal()

    assert repository.get(signal.content_hash) is None
    repository.save(FIXTURE, signal)
    loaded = repository.get(signal.content_hash)

    assert loaded == signal
    assert loaded is not None
    assert loaded.created_at.tzinfo is not None
    assert loaded.created_at == NOW

    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT fixture_date, league_code, home_team, away_team FROM context_signals"
        ).fetchone()
    finally:
        conn.close()
    assert row == ("2026-12-26", "E0", "Arsenal", "Chelsea")


def test_save_is_idempotent_by_content_hash(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    SqliteMatchRepository(db_path).migrate()
    repository = SqliteContextSignalRepository(db_path)
    first = _signal("b" * 64)
    second = ContextSignal(
        home_score=-3,
        away_score=3,
        reasoning="Different signal for the same key.",
        source="other",
        model="other-model",
        created_at=datetime(2026, 12, 25, 9, 0, tzinfo=UTC),
        content_hash=first.content_hash,
    )

    repository.save(FIXTURE, first)
    repository.save(FIXTURE, second)

    assert repository.get(first.content_hash) == first


def test_multiple_hashes_are_cached_independently(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    SqliteMatchRepository(db_path).migrate()
    repository = SqliteContextSignalRepository(db_path)
    first = _signal("c" * 64)
    second = ContextSignal(
        home_score=1,
        away_score=0,
        reasoning="Changed news yields a new cache entry.",
        source="gemini",
        model="gemini-2.5-flash",
        created_at=NOW,
        content_hash="d" * 64,
    )

    repository.save(FIXTURE, first)
    repository.save(FIXTURE, second)

    assert repository.get(first.content_hash) == first
    assert repository.get(second.content_hash) == second


def test_database_rejects_out_of_range_scores(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    SqliteMatchRepository(db_path).migrate()
    conn = sqlite3.connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO context_signals (
                    content_hash, fixture_date, league_code, home_team, away_team,
                    home_score, away_score, reasoning, source, model, created_at, cached_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "e" * 64,
                    "2026-12-26",
                    "E0",
                    "Arsenal",
                    "Chelsea",
                    4,
                    0,
                    "Bad score.",
                    "gemini",
                    "m",
                    NOW.isoformat(),
                    NOW.isoformat(),
                ),
            )
    finally:
        conn.close()
