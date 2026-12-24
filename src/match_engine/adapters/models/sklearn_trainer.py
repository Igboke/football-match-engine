"""Scikit-learn implementation of the ``ModelTrainer`` port.

Owns every machine-learning library import: pipelines standardize features
inside each training fold, fit multinomial or one-vs-rest logistic regression,
and optionally wrap them in sigmoid/isotonic calibration using internal
cross-validation on the training rows only.
"""

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from match_engine.application.dtos import CalibrationMethod, ModelKind
from match_engine.application.ports import TrainedModel
from match_engine.domain.features import FeatureRow, FixtureFeatureRow, feature_index
from match_engine.domain.models import Outcome, Probabilities


class SklearnModelTrainer:
    """Fits scikit-learn logistic models with in-fold preprocessing/calibration."""

    def __init__(self, *, calibration_cv_folds: int = 3, max_iter: int = 1000) -> None:
        if calibration_cv_folds < 2:
            raise ValueError("calibration_cv_folds must be >= 2")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        self._calibration_cv_folds = calibration_cv_folds
        self._max_iter = max_iter

    def fit(
        self,
        rows: Sequence[FeatureRow],
        *,
        feature_names: Sequence[str],
        kind: ModelKind,
        calibration: CalibrationMethod,
        seed: int,
    ) -> TrainedModel:
        if not rows:
            raise ValueError("cannot fit a model on zero rows")
        names = tuple(feature_names)
        indices = tuple(feature_index(name) for name in names)
        matrix = np.asarray(
            [[row.features[index] for index in indices] for row in rows], dtype=float
        )
        outcomes = np.asarray([row.outcome.class_index for row in rows], dtype=int)
        if kind is ModelKind.MULTINOMIAL:
            estimator = self._fit_multinomial(matrix, outcomes, calibration, seed)
            backend: _Backend = _MultinomialBackend(estimator)
        elif kind is ModelKind.ONE_VS_REST:
            home_labels = (outcomes == Outcome.HOME.class_index).astype(int)
            away_labels = (outcomes == Outcome.AWAY.class_index).astype(int)
            home_estimator = self._fit_binary(matrix, home_labels, calibration, seed)
            away_estimator = self._fit_binary(matrix, away_labels, calibration, seed)
            backend = _OneVsRestBackend(home_estimator, away_estimator)
        else:  # pragma: no cover - enum is closed
            raise ValueError(f"unknown model kind: {kind!r}")
        return SklearnTrainedModel(
            backend=backend,
            feature_names=names,
            feature_indices=indices,
        )

    def _build_pipeline(self, seed: int) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "logistic",
                    LogisticRegression(
                        solver="lbfgs",
                        max_iter=self._max_iter,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def _fit_multinomial(
        self,
        matrix: np.ndarray,
        outcomes: np.ndarray,
        calibration: CalibrationMethod,
        seed: int,
    ) -> Any:
        classes = np.unique(outcomes)
        if classes.size < 2:
            return _ConstantMultinomialEstimator(_empirical_probabilities(outcomes))
        pipeline = self._build_pipeline(seed)
        if calibration is CalibrationMethod.NONE:
            pipeline.fit(matrix, outcomes)
            return pipeline
        splitter = _calibration_splitter(outcomes, seed, self._calibration_cv_folds)
        if splitter is None:
            pipeline.fit(matrix, outcomes)
            return pipeline
        calibrated = CalibratedClassifierCV(
            estimator=cast(Any, clone(pipeline)),
            method=calibration.value,
            cv=splitter,
        )
        calibrated.fit(matrix, outcomes)
        return calibrated

    def _fit_binary(
        self,
        matrix: np.ndarray,
        labels: np.ndarray,
        calibration: CalibrationMethod,
        seed: int,
    ) -> Any:
        classes = np.unique(labels)
        if classes.size < 2:
            return _ConstantBinaryEstimator(float(labels[0]))
        pipeline = self._build_pipeline(seed)
        if calibration is CalibrationMethod.NONE:
            pipeline.fit(matrix, labels)
            return pipeline
        splitter = _calibration_splitter(labels, seed, self._calibration_cv_folds)
        if splitter is None:
            pipeline.fit(matrix, labels)
            return pipeline
        calibrated = CalibratedClassifierCV(
            estimator=cast(Any, clone(pipeline)),
            method=calibration.value,
            cv=splitter,
        )
        calibrated.fit(matrix, labels)
        return calibrated


class SklearnTrainedModel:
    """Picklable wrapper exposing probabilities without leaking sklearn types."""

    def __init__(
        self,
        *,
        backend: "_Backend",
        feature_names: tuple[str, ...],
        feature_indices: tuple[int, ...],
    ) -> None:
        self._backend = backend
        self._feature_names = feature_names
        self._feature_indices = feature_indices

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    def predict_proba(
        self, rows: Sequence[FeatureRow | FixtureFeatureRow]
    ) -> tuple[Probabilities, ...]:
        if not rows:
            return ()
        matrix = np.asarray(
            [[row.features[index] for index in self._feature_indices] for row in rows],
            dtype=float,
        )
        raw = np.asarray(self._backend.predict_proba(matrix), dtype=float)
        raw = np.clip(raw, 0.0, None)
        totals = raw.sum(axis=1, keepdims=True)
        totals = np.where(totals > 0.0, totals, 1.0)
        normalized = np.clip(raw / totals, 0.0, 1.0)
        result: list[Probabilities] = []
        for row in normalized:
            result.append(
                Probabilities(
                    home=float(row[0]),
                    draw=float(row[1]),
                    away=float(row[2]),
                )
            )
        return tuple(result)


class _Backend:
    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class _MultinomialBackend(_Backend):
    def __init__(self, estimator: Any) -> None:
        self._estimator = estimator

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        raw = np.asarray(self._estimator.predict_proba(matrix), dtype=float)
        classes = getattr(self._estimator, "classes_", np.arange(raw.shape[1]))
        expanded = np.zeros((raw.shape[0], 3), dtype=float)
        for column, class_index in enumerate(classes):
            index = int(class_index)
            if 0 <= index < 3:
                expanded[:, index] = raw[:, column]
        return expanded


class _OneVsRestBackend(_Backend):
    def __init__(self, home_estimator: Any, away_estimator: Any) -> None:
        self._home_estimator = home_estimator
        self._away_estimator = away_estimator

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        home = _positive_probability(self._home_estimator, matrix)
        away = _positive_probability(self._away_estimator, matrix)
        total = home + away
        over = total > 1.0
        safe_total = np.where(over, total, 1.0)
        home = np.where(over, home / safe_total, home)
        away = np.where(over, away / safe_total, away)
        draw = np.where(over, 0.0, 1.0 - total)
        return np.column_stack([home, draw, away])


class _ConstantBinaryEstimator:
    def __init__(self, probability: float) -> None:
        self._probability = probability

    @property
    def classes_(self) -> np.ndarray:
        return np.asarray([0, 1], dtype=int)

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        positive = np.full(matrix.shape[0], self._probability, dtype=float)
        return np.column_stack([1.0 - positive, positive])


class _ConstantMultinomialEstimator:
    def __init__(self, probabilities: np.ndarray) -> None:
        self._probabilities = probabilities

    @property
    def classes_(self) -> np.ndarray:
        return np.asarray([0, 1, 2], dtype=int)

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        return np.tile(self._probabilities, (matrix.shape[0], 1))


def _empirical_probabilities(outcomes: np.ndarray) -> np.ndarray:
    counts = np.bincount(outcomes, minlength=3).astype(float)
    total = counts.sum()
    if total <= 0.0:  # pragma: no cover - fit rejects empty rows first
        return np.asarray([1.0 / 3.0] * 3)
    return counts / total


def _calibration_splitter(labels: np.ndarray, seed: int, max_splits: int) -> StratifiedKFold | None:
    unique, counts = np.unique(labels, return_counts=True)
    if unique.size < 2:
        return None
    smallest = int(counts.min())
    if smallest < 2:
        return None
    splits = min(max_splits, smallest)
    return StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)


def _positive_probability(estimator: Any, matrix: np.ndarray) -> np.ndarray:
    raw = np.asarray(estimator.predict_proba(matrix), dtype=float)
    if raw.ndim != 2:  # pragma: no cover - sklearn always returns 2-D
        raise ValueError("predict_proba must return a 2-D array")
    if raw.shape[1] == 1:
        classes = list(getattr(estimator, "classes_", [0]))
        return raw[:, 0] if int(classes[0]) == 1 else np.zeros(raw.shape[0], dtype=float)
    classes = list(getattr(estimator, "classes_", [0, 1]))
    positive_index = classes.index(1) if 1 in classes else 1
    return raw[:, positive_index]
