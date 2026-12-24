"""SQLite predictions repository tests (schema v4, append-only rows)."""

import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from match_engine.adapters.persistence.sqlite import (
    SqliteMatchRepository,
    SqlitePredictionRepository,
)
from match_engine.domain.models import (
    ContextSignal,
    Fixture,
    Outcome,
    Probabilities,
)
from match_engine.domain.prediction import Prediction
from match_engine.domain.tiers import ConfidenceTier

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
FIXTURE = Fixture(
    fixture_date=date(2026, 12, 26),
    league_code="E0",
    home_team="Arsenal",
    away_team="Chelsea",
)


def _prediction(
    *,
    rank: int = 1,
    provisional: bool = False,
    cache_hit: bool = False,
    data_as_of: date | None = date(2026, 12, 20),
    fixture: Fixture = FIXTURE,
    reasoning: str = "Home striker returns; away defender suspended.",
) -> Prediction:
    signal = ContextSignal(
        home_score=2,
        away_score=-1,
        reasoning=reasoning,
        source="gemini",
        model="gemini-2.5-flash",
        created_at=NOW,
        content_hash="a" * 64,
    )
    return Prediction(
        fixture=fixture,
        rank=rank,
        base_probabilities=Probabilities(0.50, 0.30, 0.20),
        final_probabilities=Probabilities(0.55, 0.28, 0.17),
        predicted_outcome=Outcome.HOME,
        confidence_tier=ConfidenceTier.MEDIUM,
        context_signal=signal,
        context_cache_hit=cache_hit,
        log_odds_shift=0.24,
        provisional=provisional,
        provisional_reasons=("missing_away_elo",) if provisional else (),
        data_as_of=data_as_of,
        what_would_change_this=(
            f"{reasoning} [context: gemini/gemini-2.5-flash, "
            "scored 2026-12-24T12:00:00+00:00; results data as of 2026-12-20]"
        ),
        model_run_id="train-1",
        model_git_sha="abc123",
        predicted_at=NOW,
    )


def _fetch_rows(db_path: Path, query: str) -> list[sqlite3.Row]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(query).fetchall()
    finally:
        conn.close()


def test_migration_v4_creates_predictions_table_columns_and_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    repository = SqliteMatchRepository(db_path)
    repository.migrate()

    assert repository.schema_version() == 4
    conn = sqlite3.connect(db_path)
    try:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(predictions)")]
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'predictions'"
            )
        }
    finally:
        conn.close()
    assert columns == [
        "id",
        "predicted_at",
        "fixture_date",
        "league_code",
        "home_team",
        "away_team",
        "model_run_id",
        "model_git_sha",
        "base_home",
        "base_draw",
        "base_away",
        "final_home",
        "final_draw",
        "final_away",
        "predicted_outcome",
        "confidence_tier",
        "context_home_score",
        "context_away_score",
        "context_reasoning",
        "context_source",
        "context_model",
        "context_created_at",
        "context_content_hash",
        "context_cache_hit",
        "log_odds_shift",
        "provisional",
        "provisional_reasons",
        "data_as_of",
        "what_would_change_this",
    ]
    assert "idx_predictions_fixture" in indexes
    assert "idx_predictions_model_run" in indexes


def test_save_round_trips_all_prediction_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    SqliteMatchRepository(db_path).migrate()
    repository = SqlitePredictionRepository(db_path)
    first = _prediction()
    other_fixture = Fixture(
        fixture_date=date(2026, 12, 27),
        league_code="SP1",
        home_team="Real Madrid",
        away_team="Sevilla",
    )
    second = _prediction(
        rank=2,
        provisional=True,
        cache_hit=True,
        data_as_of=None,
        fixture=other_fixture,
        reasoning="No relevant recent news for either side.",
    )

    repository.save([first, second])

    rows = _fetch_rows(db_path, "SELECT * FROM predictions ORDER BY id")
    assert len(rows) == 2
    row = rows[0]
    assert row["predicted_at"] == NOW.isoformat()
    assert row["fixture_date"] == "2026-12-26"
    assert row["league_code"] == "E0"
    assert row["home_team"] == "Arsenal"
    assert row["away_team"] == "Chelsea"
    assert row["model_run_id"] == "train-1"
    assert row["model_git_sha"] == "abc123"
    assert (row["base_home"], row["base_draw"], row["base_away"]) == (0.5, 0.3, 0.2)
    assert (row["final_home"], row["final_draw"], row["final_away"]) == (0.55, 0.28, 0.17)
    assert row["predicted_outcome"] == "home"
    assert row["confidence_tier"] == "MEDIUM"
    assert row["context_home_score"] == 2
    assert row["context_away_score"] == -1
    assert row["context_reasoning"] == "Home striker returns; away defender suspended."
    assert row["context_source"] == "gemini"
    assert row["context_model"] == "gemini-2.5-flash"
    assert row["context_created_at"] == NOW.isoformat()
    assert row["context_content_hash"] == "a" * 64
    assert row["context_cache_hit"] == 0
    assert row["log_odds_shift"] == pytest.approx(0.24)
    assert row["provisional"] == 0
    assert json.loads(row["provisional_reasons"]) == []
    assert row["data_as_of"] == "2026-12-20"
    assert row["what_would_change_this"] == first.what_would_change_this

    second_row = rows[1]
    assert second_row["fixture_date"] == "2026-12-27"
    assert second_row["context_cache_hit"] == 1
    assert second_row["provisional"] == 1
    assert json.loads(second_row["provisional_reasons"]) == ["missing_away_elo"]
    assert second_row["data_as_of"] is None


def test_save_is_append_only_and_empty_save_writes_nothing(tmp_path: Path) -> None:
    db_path = tmp_path / "match_engine.db"
    SqliteMatchRepository(db_path).migrate()
    repository = SqlitePredictionRepository(db_path)

    repository.save([])
    repository.save([_prediction(rank=1)])
    repository.save([_prediction(rank=1)])

    rows = _fetch_rows(db_path, "SELECT id, predicted_at, home_team FROM predictions ORDER BY id")
    assert [(row["id"], row["home_team"]) for row in rows] == [
        (1, "Arsenal"),
        (2, "Arsenal"),
    ]


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("predicted_outcome", "home_win"),
        ("confidence_tier", "high"),
        ("context_home_score", 4),
        ("context_cache_hit", 2),
        ("provisional", -1),
    ],
)
def test_database_constraints_reject_invalid_prediction_values(
    tmp_path: Path, column: str, value: object
) -> None:
    db_path = tmp_path / "match_engine.db"
    SqliteMatchRepository(db_path).migrate()
    conn = sqlite3.connect(db_path)
    try:
        values: dict[str, object] = {
            "predicted_at": NOW.isoformat(),
            "fixture_date": "2026-12-26",
            "league_code": "E0",
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "model_run_id": "train-1",
            "model_git_sha": "abc123",
            "base_home": 0.5,
            "base_draw": 0.3,
            "base_away": 0.2,
            "final_home": 0.55,
            "final_draw": 0.28,
            "final_away": 0.17,
            "predicted_outcome": "home",
            "confidence_tier": "MEDIUM",
            "context_home_score": 2,
            "context_away_score": -1,
            "context_reasoning": "Reason.",
            "context_source": "gemini",
            "context_model": "m",
            "context_created_at": NOW.isoformat(),
            "context_content_hash": "a" * 64,
            "context_cache_hit": 0,
            "log_odds_shift": 0.24,
            "provisional": 0,
            "provisional_reasons": "[]",
            "data_as_of": None,
            "what_would_change_this": "Reason [context: gemini/m]",
        }
        values[column] = value
        placeholders = ",".join("?" for _ in values)
        columns = ",".join(values)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                f"INSERT INTO predictions ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
    finally:
        conn.close()
