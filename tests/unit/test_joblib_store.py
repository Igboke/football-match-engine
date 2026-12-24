"""Joblib model store adapter: atomic writes, metadata round-trip, latest run."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest

from match_engine.adapters.models.joblib_store import JoblibModelStore
from match_engine.application.dtos import (
    ExperimentSummary,
    FeatureDecision,
    FoldSummary,
    MetricSummary,
    ModelRunMetadata,
)
from match_engine.domain.features import FeatureRow
from match_engine.domain.models import Probabilities

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


@dataclass(frozen=True)
class _DummyModel:
    feature_names: tuple[str, ...] = ("elo_diff",)
    bias: float = 0.0

    def predict_proba(self, rows: tuple[FeatureRow, ...]) -> tuple[Probabilities, ...]:
        return tuple(Probabilities(1 / 3, 1 / 3, 1 / 3) for _ in rows)


def _metadata(run_id: str, computed_at: datetime, *, feature: str = "elo_diff") -> ModelRunMetadata:
    metric = MetricSummary(matches=4, log_loss=1.01, brier=0.61, accuracy=0.5)
    fold = FoldSummary(
        fold=1,
        test_season="2023/24",
        train_matches=8,
        test_matches=4,
        log_loss=1.01,
        brier=0.61,
        accuracy=0.5,
        frequency_log_loss=1.08,
        frequency_brier=0.64,
        frequency_accuracy=0.45,
        home_baseline_accuracy=0.45,
    )
    experiment = ExperimentSummary(
        name="model=multinomial,calibration=none",
        model_kind="multinomial",
        calibration="none",
        feature_names=(feature,),
        pooled=metric,
        folds=(fold,),
    )
    decision = FeatureDecision(
        candidate="recent_form",
        added_features=("home_form_gf5",),
        previous_log_loss=1.03,
        candidate_log_loss=1.01,
        delta_log_loss=-0.02,
        folds_improved=1,
        folds_total=1,
        kept=True,
        reason="kept: test",
    )
    return ModelRunMetadata(
        run_id=run_id,
        computed_at=computed_at,
        git_sha="abc123",
        config_hash="f" * 64,
        seed=42,
        feature_names=(feature,),
        model_kind="multinomial",
        calibration="sigmoid",
        training_matches=12,
        training_seasons=("2021/22", "2022/23", "2023/24"),
        fold_count=2,
        selected_metrics=metric,
        selected_folds=(fold,),
        experiments=(experiment,),
        feature_decisions=(decision,),
        baseline_frequency=metric,
        always_home_accuracy=0.45,
        expected_calibration_error=0.012,
        reliability_csv="reports/reliability.csv",
        reliability_png="reports/reliability.png",
    )


def test_save_and_load_roundtrip_metadata_and_model(tmp_path: Path) -> None:
    store = JoblibModelStore(tmp_path / "artifacts")
    model = _DummyModel(feature_names=("elo_diff", "home_advantage"), bias=1.5)
    metadata = _metadata("train-1", NOW, feature="elo_diff")

    stored = store.save_run(model, metadata)

    run_dir = tmp_path / "artifacts" / "train-1"
    assert stored.metadata == metadata
    assert stored.artifact_dir == str(run_dir)
    assert stored.model_path == str(run_dir / "model.joblib")
    assert (run_dir / "model.joblib").is_file()
    assert (run_dir / "metadata.json").is_file()
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "metadata.json",
        "model.joblib",
    ]

    loaded = store.load_model("train-1")
    assert loaded == model
    assert store.latest_run() == stored


def test_metadata_json_is_sorted_and_contains_audit_fields(tmp_path: Path) -> None:
    store = JoblibModelStore(tmp_path / "artifacts")
    store.save_run(_DummyModel(), _metadata("train-1", NOW))

    text = (tmp_path / "artifacts" / "train-1" / "metadata.json").read_text(encoding="utf-8")

    assert text.endswith("\n")
    for token in (
        '"schema_version": 1',
        '"run_id": "train-1"',
        '"computed_at": "2026-12-24T12:00:00+00:00"',
        '"git_sha": "abc123"',
        '"config_hash": "ffffffff',
        '"feature_names": [\n    "elo_diff"\n  ]',
        '"selected_folds"',
        '"feature_decisions"',
        '"expected_calibration_error": 0.012',
    ):
        assert token in text, token


def test_latest_run_uses_computed_at_and_ignores_unrelated_entries(tmp_path: Path) -> None:
    store = JoblibModelStore(tmp_path / "artifacts")
    earlier = _metadata("train-old", datetime(2026, 12, 24, 11, 0, tzinfo=UTC))
    later = _metadata("train-new", datetime(2026, 12, 24, 13, 0, tzinfo=UTC))
    store.save_run(_DummyModel(bias=1.0), later)
    store.save_run(_DummyModel(bias=2.0), earlier)
    stray_dir = tmp_path / "artifacts" / "empty-dir"
    stray_dir.mkdir()
    (tmp_path / "artifacts" / "notes.txt").write_text("ignore", encoding="utf-8")

    latest = store.latest_run()

    assert latest is not None
    assert latest.metadata.run_id == "train-new"
    assert latest.metadata.computed_at == later.computed_at
    assert latest.model_path == str(tmp_path / "artifacts" / "train-new" / "model.joblib")


def test_latest_run_returns_none_when_nothing_was_saved(tmp_path: Path) -> None:
    assert JoblibModelStore(tmp_path / "missing").latest_run() is None
    empty = tmp_path / "artifacts"
    empty.mkdir()
    assert JoblibModelStore(empty).latest_run() is None


def test_load_model_missing_run_raises_file_not_found(tmp_path: Path) -> None:
    store = JoblibModelStore(tmp_path / "artifacts")
    with pytest.raises(FileNotFoundError):
        store.load_model("train-missing")
