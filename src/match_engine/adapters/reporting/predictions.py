"""File implementation of the ``PredictionReportWriter`` port.

Writes the latest prediction sheet atomically to fixed filenames
``reports/predictions.json`` and ``reports/predictions.csv``. Both files carry
the same ranked fields; JSON also carries run metadata, fixed tier thresholds,
and the adjustment configuration for auditability.
"""

import csv
import io
import json
from pathlib import Path
from typing import Any

from match_engine.application.dtos import PredictionSheet, SkippedFixture
from match_engine.domain.prediction import Prediction

_CSV_COLUMNS: tuple[str, ...] = (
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
)


class FilePredictionReportWriter:
    """Write JSON and CSV prediction sheets into ``reports_dir``."""

    def __init__(self, reports_dir: Path) -> None:
        self._reports_dir = reports_dir

    def write(self, sheet: PredictionSheet) -> tuple[str, str]:
        self._reports_dir.mkdir(parents=True, exist_ok=True)
        json_path = self._reports_dir / "predictions.json"
        csv_path = self._reports_dir / "predictions.csv"
        payload = _sheet_to_json(sheet)
        _atomic_write_text(
            json_path,
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
        )
        _atomic_write_text(csv_path, _sheet_to_csv(sheet))
        return str(json_path), str(csv_path)


def _sheet_to_json(sheet: PredictionSheet) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "generated_at": sheet.generated_at.isoformat(),
        "model": {
            "run_id": sheet.model_run_id,
            "kind": sheet.model_kind,
            "calibration": sheet.model_calibration,
            "git_sha": sheet.model_git_sha,
        },
        "tier_thresholds": {
            "HIGH": sheet.tier_high_min,
            "MEDIUM": sheet.tier_medium_min,
        },
        "adjustment": {
            "log_odds_per_point": sheet.log_odds_per_point,
            "max_log_odds_shift": sheet.max_log_odds_shift,
        },
        "predictions": [_prediction_to_json(item) for item in sheet.predictions],
        "skipped": [_skipped_to_json(item) for item in sheet.skipped],
    }


def _prediction_to_json(prediction: Prediction) -> dict[str, Any]:
    fixture = prediction.fixture
    base = prediction.base_probabilities
    final = prediction.final_probabilities
    signal = prediction.context_signal
    return {
        "rank": prediction.rank,
        "fixture_date": fixture.fixture_date.isoformat(),
        "league_code": fixture.league_code,
        "home_team": fixture.home_team,
        "away_team": fixture.away_team,
        "base_probabilities": {
            "home": base.home,
            "draw": base.draw,
            "away": base.away,
        },
        "final_probabilities": {
            "home": final.home,
            "draw": final.draw,
            "away": final.away,
        },
        "predicted_outcome": prediction.predicted_outcome.value,
        "confidence_tier": prediction.confidence_tier.value,
        "context": {
            "home_score": signal.home_score,
            "away_score": signal.away_score,
            "reasoning": signal.reasoning,
            "source": signal.source,
            "model": signal.model,
            "created_at": signal.created_at.isoformat(),
            "content_hash": signal.content_hash,
            "cache_hit": prediction.context_cache_hit,
        },
        "log_odds_shift": prediction.log_odds_shift,
        "provisional": prediction.provisional,
        "provisional_reasons": list(prediction.provisional_reasons),
        "data_as_of": (
            prediction.data_as_of.isoformat() if prediction.data_as_of is not None else None
        ),
        "what_would_change_this": prediction.what_would_change_this,
        "model_run_id": prediction.model_run_id,
        "model_git_sha": prediction.model_git_sha,
        "predicted_at": prediction.predicted_at.isoformat(),
    }


def _skipped_to_json(item: SkippedFixture) -> dict[str, Any]:
    fixture = item.fixture
    return {
        "fixture_date": fixture.fixture_date.isoformat(),
        "league_code": fixture.league_code,
        "home_team": fixture.home_team,
        "away_team": fixture.away_team,
        "reason": item.reason,
    }


def _sheet_to_csv(sheet: PredictionSheet) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(_CSV_COLUMNS)
    for prediction in sheet.predictions:
        writer.writerow(_prediction_to_csv_row(prediction))
    return buffer.getvalue()


def _prediction_to_csv_row(prediction: Prediction) -> list[object]:
    fixture = prediction.fixture
    base = prediction.base_probabilities
    final = prediction.final_probabilities
    signal = prediction.context_signal
    return [
        prediction.rank,
        fixture.fixture_date.isoformat(),
        fixture.league_code,
        fixture.home_team,
        fixture.away_team,
        prediction.predicted_outcome.value,
        prediction.confidence_tier.value,
        f"{base.home:.10f}",
        f"{base.draw:.10f}",
        f"{base.away:.10f}",
        f"{final.home:.10f}",
        f"{final.draw:.10f}",
        f"{final.away:.10f}",
        signal.home_score,
        signal.away_score,
        signal.reasoning,
        signal.source,
        signal.model,
        signal.created_at.isoformat(),
        signal.content_hash,
        "true" if prediction.context_cache_hit else "false",
        f"{prediction.log_odds_shift:.6f}",
        "true" if prediction.provisional else "false",
        json.dumps(list(prediction.provisional_reasons)),
        prediction.data_as_of.isoformat() if prediction.data_as_of is not None else "",
        prediction.what_would_change_this,
        prediction.model_run_id,
        prediction.model_git_sha,
        prediction.predicted_at.isoformat(),
    ]


def _atomic_write_text(path: Path, content: str) -> None:
    temp = path.with_name(path.name + ".part")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)
