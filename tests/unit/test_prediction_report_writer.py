"""Prediction report writer tests: JSON/CSV contents, ordering, atomic overwrite."""

import csv
import json
from datetime import UTC, date, datetime
from pathlib import Path

from match_engine.adapters.reporting.predictions import FilePredictionReportWriter
from match_engine.application.dtos import PredictionSheet, SkippedFixture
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
SKIPPED_FIXTURE = Fixture(
    fixture_date=date(2026, 12, 27),
    league_code="E0",
    home_team="Arsenal",
    away_team="Newcastle",
)


def _prediction(*, rank: int = 1, fixture: Fixture = FIXTURE) -> Prediction:
    fixture_date = fixture.fixture_date
    signal = ContextSignal(
        home_score=2,
        away_score=-1,
        reasoning="Home striker returns; away defender suspended.",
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
        context_cache_hit=False,
        log_odds_shift=0.24,
        provisional=True,
        provisional_reasons=("missing_away_elo",),
        data_as_of=date(2026, 12, 20) if fixture_date.day == 26 else None,
        what_would_change_this=(
            "Home striker returns; away defender suspended. "
            "[context: gemini/gemini-2.5-flash, scored 2026-12-24T12:00:00+00:00; "
            "results data as of 2026-12-20] [provisional: missing_away_elo]"
        ),
        model_run_id="train-1",
        model_git_sha="abc123",
        predicted_at=NOW,
    )


def _sheet(
    *,
    predictions: tuple[Prediction, ...] | None = None,
    skipped: tuple[SkippedFixture, ...] | None = None,
) -> PredictionSheet:
    return PredictionSheet(
        generated_at=NOW,
        model_run_id="train-1",
        model_kind="multinomial",
        model_calibration="sigmoid",
        model_git_sha="abc123",
        tier_high_min=0.60,
        tier_medium_min=0.45,
        log_odds_per_point=0.08,
        max_log_odds_shift=0.30,
        predictions=predictions if predictions is not None else (_prediction(),),
        skipped=skipped
        if skipped is not None
        else (
            SkippedFixture(
                fixture=SKIPPED_FIXTURE,
                reason="missing_away_elo",
            ),
        ),
    )


def test_write_creates_json_and_csv_with_ranked_fields(tmp_path: Path) -> None:
    writer = FilePredictionReportWriter(tmp_path / "reports")
    second_fixture = Fixture(
        fixture_date=date(2026, 12, 27),
        league_code="SP1",
        home_team="Real Madrid",
        away_team="Sevilla",
    )
    sheet = _sheet(
        predictions=(
            _prediction(rank=1),
            _prediction(rank=2, fixture=second_fixture),
        )
    )

    json_path, csv_path = writer.write(sheet)

    assert json_path == str(tmp_path / "reports" / "predictions.json")
    assert csv_path == str(tmp_path / "reports" / "predictions.csv")
    reports_dir = tmp_path / "reports"
    assert sorted(path.name for path in reports_dir.iterdir()) == [
        "predictions.csv",
        "predictions.json",
    ]
    assert Path(json_path).read_text(encoding="utf-8").endswith("\n")

    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["generated_at"] == "2026-12-24T12:00:00+00:00"
    assert payload["model"] == {
        "run_id": "train-1",
        "kind": "multinomial",
        "calibration": "sigmoid",
        "git_sha": "abc123",
    }
    assert payload["tier_thresholds"] == {"HIGH": 0.6, "MEDIUM": 0.45}
    assert payload["adjustment"] == {
        "log_odds_per_point": 0.08,
        "max_log_odds_shift": 0.3,
    }
    assert len(payload["predictions"]) == 2
    first = payload["predictions"][0]
    assert first["rank"] == 1
    assert first["fixture_date"] == "2026-12-26"
    assert first["league_code"] == "E0"
    assert first["home_team"] == "Arsenal"
    assert first["away_team"] == "Chelsea"
    assert first["base_probabilities"] == {"home": 0.5, "draw": 0.3, "away": 0.2}
    assert first["final_probabilities"] == {"home": 0.55, "draw": 0.28, "away": 0.17}
    assert first["predicted_outcome"] == "home"
    assert first["confidence_tier"] == "MEDIUM"
    assert first["context"] == {
        "home_score": 2,
        "away_score": -1,
        "reasoning": "Home striker returns; away defender suspended.",
        "source": "gemini",
        "model": "gemini-2.5-flash",
        "created_at": "2026-12-24T12:00:00+00:00",
        "content_hash": "a" * 64,
        "cache_hit": False,
    }
    assert first["log_odds_shift"] == 0.24
    assert first["provisional"] is True
    assert first["provisional_reasons"] == ["missing_away_elo"]
    assert first["data_as_of"] == "2026-12-20"
    assert first["what_would_change_this"] == _prediction().what_would_change_this
    assert first["model_run_id"] == "train-1"
    assert first["model_git_sha"] == "abc123"
    assert first["predicted_at"] == "2026-12-24T12:00:00+00:00"
    second = payload["predictions"][1]
    assert second["rank"] == 2
    assert second["fixture_date"] == "2026-12-27"
    assert second["data_as_of"] is None
    assert payload["skipped"] == [
        {
            "fixture_date": "2026-12-27",
            "league_code": "E0",
            "home_team": "Arsenal",
            "away_team": "Newcastle",
            "reason": "missing_away_elo",
        }
    ]

    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 3
    assert rows[0] == [
        "rank",
        "fixture_date",
        "league_code",
        "home_team",
        "away_team",
        "predicted_outcome",
        "confidence_tier",
        "base_home",
        "base_draw",
        "base_away",
        "final_home",
        "final_draw",
        "final_away",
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
        "model_run_id",
        "model_git_sha",
        "predicted_at",
    ]
    row = rows[1]
    assert row[0] == "1"
    assert row[1:7] == ["2026-12-26", "E0", "Arsenal", "Chelsea", "home", "MEDIUM"]
    assert row[7:13] == [
        "0.5000000000",
        "0.3000000000",
        "0.2000000000",
        "0.5500000000",
        "0.2800000000",
        "0.1700000000",
    ]
    assert row[13:15] == ["2", "-1"]
    assert row[15:18] == [
        "Home striker returns; away defender suspended.",
        "gemini",
        "gemini-2.5-flash",
    ]
    assert row[18] == "2026-12-24T12:00:00+00:00"
    assert row[19] == "a" * 64
    assert row[20] == "false"
    assert row[21] == "0.240000"
    assert row[22] == "true"
    assert row[23] == '["missing_away_elo"]'
    assert row[24] == "2026-12-20"
    assert row[25] == _prediction().what_would_change_this
    assert row[26:29] == ["train-1", "abc123", "2026-12-24T12:00:00+00:00"]
    assert rows[2][24] == ""


def test_write_overwrites_previous_sheet_atomically_and_handles_empty(tmp_path: Path) -> None:
    writer = FilePredictionReportWriter(tmp_path / "reports")
    writer.write(_sheet())

    json_path, csv_path = writer.write(
        _sheet(predictions=(), skipped=(SkippedFixture(SKIPPED_FIXTURE, "missing_away_elo"),))
    )

    reports_dir = tmp_path / "reports"
    assert sorted(path.name for path in reports_dir.iterdir()) == [
        "predictions.csv",
        "predictions.json",
    ]
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert payload["predictions"] == []
    assert len(payload["skipped"]) == 1
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 1
