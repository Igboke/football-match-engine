"""Joblib-backed implementation of the ``ModelStore`` port.

Artifacts live under ``artifacts/<run_id>/model.joblib`` and
``artifacts/<run_id>/metadata.json``; both files are written to a ``.part```
temp path first and atomically renamed into place.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import joblib

from match_engine.application.dtos import (
    ExperimentSummary,
    FeatureDecision,
    FoldSummary,
    MetricSummary,
    ModelRunMetadata,
    StoredModelRun,
)
from match_engine.application.ports import TrainedModel


class JoblibModelStore:
    """Persist fitted models with joblib and metadata as JSON."""

    def __init__(self, artifacts_dir: Path) -> None:
        self._artifacts_dir = artifacts_dir

    def save_run(self, model: TrainedModel, metadata: ModelRunMetadata) -> StoredModelRun:
        run_dir = self._artifacts_dir / metadata.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        model_path = run_dir / "model.joblib"
        metadata_path = run_dir / "metadata.json"
        _atomic_joblib_dump(model, model_path)
        _atomic_write_text(
            metadata_path,
            json.dumps(_metadata_to_dict(metadata), indent=2, sort_keys=True) + "\n",
        )
        return StoredModelRun(
            metadata=metadata,
            artifact_dir=str(run_dir),
            model_path=str(model_path),
        )

    def latest_run(self) -> StoredModelRun | None:
        if not self._artifacts_dir.is_dir():
            return None
        newest: tuple[tuple[datetime, str], StoredModelRun] | None = None
        for run_dir in sorted(self._artifacts_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            metadata_path = run_dir / "metadata.json"
            if not metadata_path.is_file():
                continue
            metadata = _metadata_from_dict(
                cast(dict[str, Any], json.loads(metadata_path.read_text(encoding="utf-8")))
            )
            stored = StoredModelRun(
                metadata=metadata,
                artifact_dir=str(run_dir),
                model_path=str(run_dir / "model.joblib"),
            )
            key = (metadata.computed_at, metadata.run_id)
            if newest is None or key > newest[0]:
                newest = (key, stored)
        return newest[1] if newest is not None else None

    def load_model(self, run_id: str) -> TrainedModel:
        model_path = self._artifacts_dir / run_id / "model.joblib"
        loaded = cast(TrainedModel, joblib.load(model_path))
        return loaded


def _atomic_joblib_dump(model: TrainedModel, path: Path) -> None:
    temp = path.with_name(path.name + ".part")
    joblib.dump(model, temp)
    temp.replace(path)


def _atomic_write_text(path: Path, content: str) -> None:
    temp = path.with_name(path.name + ".part")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def _metrics_to_dict(metrics: MetricSummary) -> dict[str, Any]:
    return {
        "matches": metrics.matches,
        "log_loss": metrics.log_loss,
        "brier": metrics.brier,
        "accuracy": metrics.accuracy,
    }


def _metrics_from_dict(data: dict[str, Any]) -> MetricSummary:
    return MetricSummary(
        matches=int(data["matches"]),
        log_loss=float(data["log_loss"]),
        brier=float(data["brier"]),
        accuracy=float(data["accuracy"]),
    )


def _fold_to_dict(fold: FoldSummary) -> dict[str, Any]:
    return {
        "fold": fold.fold,
        "test_season": fold.test_season,
        "train_matches": fold.train_matches,
        "test_matches": fold.test_matches,
        "log_loss": fold.log_loss,
        "brier": fold.brier,
        "accuracy": fold.accuracy,
        "frequency_log_loss": fold.frequency_log_loss,
        "frequency_brier": fold.frequency_brier,
        "frequency_accuracy": fold.frequency_accuracy,
        "home_baseline_accuracy": fold.home_baseline_accuracy,
    }


def _fold_from_dict(data: dict[str, Any]) -> FoldSummary:
    return FoldSummary(
        fold=int(data["fold"]),
        test_season=str(data["test_season"]),
        train_matches=int(data["train_matches"]),
        test_matches=int(data["test_matches"]),
        log_loss=float(data["log_loss"]),
        brier=float(data["brier"]),
        accuracy=float(data["accuracy"]),
        frequency_log_loss=float(data["frequency_log_loss"]),
        frequency_brier=float(data["frequency_brier"]),
        frequency_accuracy=float(data["frequency_accuracy"]),
        home_baseline_accuracy=float(data["home_baseline_accuracy"]),
    )


def _experiment_to_dict(experiment: ExperimentSummary) -> dict[str, Any]:
    return {
        "name": experiment.name,
        "model_kind": experiment.model_kind,
        "calibration": experiment.calibration,
        "feature_names": list(experiment.feature_names),
        "pooled": _metrics_to_dict(experiment.pooled),
        "folds": [_fold_to_dict(fold) for fold in experiment.folds],
    }


def _experiment_from_dict(data: dict[str, Any]) -> ExperimentSummary:
    return ExperimentSummary(
        name=str(data["name"]),
        model_kind=str(data["model_kind"]),
        calibration=str(data["calibration"]),
        feature_names=tuple(str(name) for name in data["feature_names"]),
        pooled=_metrics_from_dict(data["pooled"]),
        folds=tuple(_fold_from_dict(item) for item in data["folds"]),
    )


def _decision_to_dict(decision: FeatureDecision) -> dict[str, Any]:
    return {
        "candidate": decision.candidate,
        "added_features": list(decision.added_features),
        "previous_log_loss": decision.previous_log_loss,
        "candidate_log_loss": decision.candidate_log_loss,
        "delta_log_loss": decision.delta_log_loss,
        "folds_improved": decision.folds_improved,
        "folds_total": decision.folds_total,
        "kept": decision.kept,
        "reason": decision.reason,
    }


def _decision_from_dict(data: dict[str, Any]) -> FeatureDecision:
    return FeatureDecision(
        candidate=str(data["candidate"]),
        added_features=tuple(str(name) for name in data["added_features"]),
        previous_log_loss=float(data["previous_log_loss"]),
        candidate_log_loss=float(data["candidate_log_loss"]),
        delta_log_loss=float(data["delta_log_loss"]),
        folds_improved=int(data["folds_improved"]),
        folds_total=int(data["folds_total"]),
        kept=bool(data["kept"]),
        reason=str(data["reason"]),
    )


def _metadata_to_dict(metadata: ModelRunMetadata) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "run_id": metadata.run_id,
        "computed_at": metadata.computed_at.isoformat(),
        "git_sha": metadata.git_sha,
        "config_hash": metadata.config_hash,
        "seed": metadata.seed,
        "feature_names": list(metadata.feature_names),
        "model_kind": metadata.model_kind,
        "calibration": metadata.calibration,
        "training_matches": metadata.training_matches,
        "training_seasons": list(metadata.training_seasons),
        "fold_count": metadata.fold_count,
        "selected_metrics": _metrics_to_dict(metadata.selected_metrics),
        "selected_folds": [_fold_to_dict(fold) for fold in metadata.selected_folds],
        "experiments": [_experiment_to_dict(item) for item in metadata.experiments],
        "feature_decisions": [_decision_to_dict(item) for item in metadata.feature_decisions],
        "baseline_frequency": _metrics_to_dict(metadata.baseline_frequency),
        "always_home_accuracy": metadata.always_home_accuracy,
        "expected_calibration_error": metadata.expected_calibration_error,
        "reliability_csv": metadata.reliability_csv,
        "reliability_png": metadata.reliability_png,
    }


def _metadata_from_dict(data: dict[str, Any]) -> ModelRunMetadata:
    return ModelRunMetadata(
        run_id=str(data["run_id"]),
        computed_at=datetime.fromisoformat(str(data["computed_at"])),
        git_sha=str(data["git_sha"]),
        config_hash=str(data["config_hash"]),
        seed=int(data["seed"]),
        feature_names=tuple(str(name) for name in data["feature_names"]),
        model_kind=str(data["model_kind"]),
        calibration=str(data["calibration"]),
        training_matches=int(data["training_matches"]),
        training_seasons=tuple(str(season) for season in data["training_seasons"]),
        fold_count=int(data["fold_count"]),
        selected_metrics=_metrics_from_dict(data["selected_metrics"]),
        selected_folds=tuple(_fold_from_dict(item) for item in data["selected_folds"]),
        experiments=tuple(_experiment_from_dict(item) for item in data["experiments"]),
        feature_decisions=tuple(_decision_from_dict(item) for item in data["feature_decisions"]),
        baseline_frequency=_metrics_from_dict(data["baseline_frequency"]),
        always_home_accuracy=float(data["always_home_accuracy"]),
        expected_calibration_error=float(data["expected_calibration_error"]),
        reliability_csv=str(data["reliability_csv"]),
        reliability_png=str(data["reliability_png"]),
    )
