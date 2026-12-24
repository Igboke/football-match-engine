"""Walk-forward model training, calibration selection, and feature ablation.

Phase 3 (decision D-004): build as-of features, split strictly by season
(train on earlier seasons, test on the next), compare multinomial vs
one-vs-rest logistic regression and raw/sigmoid/isotonic calibration only on
held-out folds, record the decision rules, fit the final model on all rows, and
persist model + metadata + reliability report.
"""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field

from match_engine.application.dtos import (
    CalibrationMethod,
    ExperimentSummary,
    FeatureDecision,
    FoldSummary,
    MetricSummary,
    ModelKind,
    ModelRunMetadata,
    ReliabilityPoint,
)
from match_engine.application.errors import (
    DataNotIngestedError,
    RatingsNotComputedError,
    TrainingDataError,
)
from match_engine.application.ports import (
    Clock,
    EnvironmentInfo,
    MatchRepository,
    ModelStore,
    ModelTrainer,
    RatingsRepository,
    ReportWriter,
    TrainedModel,
)
from match_engine.domain.calibration import (
    accuracy,
    brier_score,
    expected_calibration_error,
    log_loss,
    reliability_bins,
)
from match_engine.domain.errors import MissingEloSnapshotError
from match_engine.domain.features import (
    BASELINE_FEATURE_NAMES,
    ELO_FEATURES,
    FEATURE_NAMES,
    FORM_FEATURES,
    REST_FEATURES,
    SHOTS_FEATURES,
    FeatureConfig,
    build_feature_rows,
)
from match_engine.domain.models import Outcome, Probabilities
from match_engine.domain.validation import SeasonFold, build_season_folds, season_chronology

_SELECTION_EPSILON = 1e-9
_RELIABILITY_BINS = 10
_MODEL_KINDS: tuple[ModelKind, ...] = (ModelKind.MULTINOMIAL, ModelKind.ONE_VS_REST)
_CALIBRATIONS: tuple[CalibrationMethod, ...] = (
    CalibrationMethod.NONE,
    CalibrationMethod.SIGMOID,
    CalibrationMethod.ISOTONIC,
)
_CALIBRATION_ORDER: dict[CalibrationMethod, int] = {
    CalibrationMethod.NONE: 0,
    CalibrationMethod.SIGMOID: 1,
    CalibrationMethod.ISOTONIC: 2,
}
_FEATURE_STAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("recent_form", FORM_FEATURES),
    ("rest_days", REST_FEATURES),
    ("shots_on_target_form", SHOTS_FEATURES),
)


@dataclass(frozen=True, slots=True)
class TrainModelConfig:
    """Reproducible inputs to a training run."""

    seed: int = 42
    feature_config: FeatureConfig = field(default_factory=FeatureConfig)


@dataclass(frozen=True, slots=True)
class TrainModelReport:
    """Result of ``match-engine train`` for CLI rendering."""

    metadata: ModelRunMetadata
    artifact_dir: str
    model_path: str


@dataclass(frozen=True, slots=True)
class _ConfigResult:
    kind: ModelKind
    calibration: CalibrationMethod
    feature_names: tuple[str, ...]
    fold_metrics: tuple[MetricSummary, ...]
    pooled: MetricSummary
    predictions: tuple[Probabilities, ...]
    outcomes: tuple[Outcome, ...]


@dataclass(frozen=True, slots=True)
class _BaselineFold:
    metrics: MetricSummary
    always_home_accuracy: float


class TrainModelUseCase:
    """Train walk-forward models, choose config/features, and save the winner."""

    def __init__(
        self,
        *,
        matches: MatchRepository,
        ratings: RatingsRepository,
        trainer: ModelTrainer,
        store: ModelStore,
        reports: ReportWriter,
        clock: Clock,
        environment: EnvironmentInfo,
    ) -> None:
        self._matches = matches
        self._ratings = ratings
        self._trainer = trainer
        self._store = store
        self._reports = reports
        self._clock = clock
        self._environment = environment

    def run(self, config: TrainModelConfig | None = None) -> TrainModelReport:
        """Run the full Phase 3 experiment and persist the selected model."""
        cfg = config if config is not None else TrainModelConfig()
        matches = self._matches.all_matches()
        if not matches:
            raise DataNotIngestedError(
                "no matches stored; run 'match-engine ingest' before training"
            )
        snapshots = self._ratings.elo_snapshots()
        if not snapshots:
            raise RatingsNotComputedError(
                "no Elo ratings stored; run 'match-engine ratings' before training"
            )
        try:
            feature_rows = build_feature_rows(matches, snapshots, cfg.feature_config)
        except MissingEloSnapshotError as exc:
            raise RatingsNotComputedError(
                f"stored Elo ratings are incomplete ({exc}); "
                "run 'match-engine ratings' before training"
            ) from exc

        folds = build_season_folds(feature_rows)
        if not folds:
            seasons = season_chronology(feature_rows)
            raise TrainingDataError(
                "need at least 2 seasons of matches for walk-forward training "
                f"(found {len(seasons)}); ingest more seasons first"
            )

        baselines, baseline_pooled, always_home_accuracy = _evaluate_baselines(folds)
        cache: dict[tuple[tuple[str, ...], ModelKind, CalibrationMethod], _ConfigResult] = {}
        experiments: list[ExperimentSummary] = []

        def evaluate(
            feature_names: tuple[str, ...],
            kind: ModelKind,
            calibration: CalibrationMethod,
        ) -> _ConfigResult:
            key = (feature_names, kind, calibration)
            if key not in cache:
                cache[key] = self._evaluate_config(
                    folds,
                    feature_names=feature_names,
                    kind=kind,
                    calibration=calibration,
                    seed=cfg.seed,
                )
            return cache[key]

        matrix: dict[tuple[ModelKind, CalibrationMethod], _ConfigResult] = {}
        for kind in _MODEL_KINDS:
            for calibration in _CALIBRATIONS:
                result = evaluate(BASELINE_FEATURE_NAMES, kind, calibration)
                matrix[(kind, calibration)] = result
                experiments.append(
                    _experiment_summary(
                        f"model={kind.value},calibration={calibration.value}",
                        result,
                        folds,
                        baselines,
                    )
                )

        raw_multinomial = matrix[(ModelKind.MULTINOMIAL, CalibrationMethod.NONE)].pooled
        raw_ovr = matrix[(ModelKind.ONE_VS_REST, CalibrationMethod.NONE)].pooled
        selected_kind = (
            ModelKind.MULTINOMIAL
            if raw_multinomial.log_loss <= raw_ovr.log_loss
            else ModelKind.ONE_VS_REST
        )
        selected_calibration = min(
            _CALIBRATIONS,
            key=lambda method: (
                matrix[(selected_kind, method)].pooled.brier,
                matrix[(selected_kind, method)].pooled.log_loss,
                _CALIBRATION_ORDER[method],
            ),
        )

        current_features = ELO_FEATURES
        current_result = evaluate(current_features, selected_kind, selected_calibration)
        experiments.append(
            _experiment_summary(
                "features=elo_only",
                current_result,
                folds,
                baselines,
            )
        )
        feature_decisions: list[FeatureDecision] = []
        for candidate, added_features in _FEATURE_STAGES:
            candidate_features = current_features + added_features
            candidate_result = evaluate(candidate_features, selected_kind, selected_calibration)
            experiments.append(
                _experiment_summary(
                    f"features={candidate}",
                    candidate_result,
                    folds,
                    baselines,
                )
            )
            delta = candidate_result.pooled.log_loss - current_result.pooled.log_loss
            folds_improved = sum(
                1
                for candidate_fold, current_fold in zip(
                    candidate_result.fold_metrics, current_result.fold_metrics, strict=True
                )
                if candidate_fold.log_loss < current_fold.log_loss - _SELECTION_EPSILON
            )
            folds_total = len(folds)
            pooled_improved = delta < -_SELECTION_EPSILON
            majority_improved = folds_improved * 2 > folds_total
            kept = pooled_improved and majority_improved
            if kept:
                reason = (
                    f"kept: pooled log loss improved by {-delta:.5f} and "
                    f"{folds_improved}/{folds_total} folds improved"
                )
            elif not pooled_improved:
                reason = f"dropped: pooled log loss did not improve (delta {delta:+.5f})"
            else:
                reason = (
                    "dropped: pooled log loss improved but only "
                    f"{folds_improved}/{folds_total} folds improved"
                )
            feature_decisions.append(
                FeatureDecision(
                    candidate=candidate,
                    added_features=added_features,
                    previous_log_loss=current_result.pooled.log_loss,
                    candidate_log_loss=candidate_result.pooled.log_loss,
                    delta_log_loss=delta,
                    folds_improved=folds_improved,
                    folds_total=folds_total,
                    kept=kept,
                    reason=reason,
                )
            )
            if kept:
                current_features = candidate_features
                current_result = candidate_result

        selected_folds = _fold_summaries(current_result, folds, baselines)
        points: list[ReliabilityPoint] = []
        for outcome in (Outcome.HOME, Outcome.DRAW, Outcome.AWAY):
            for item in reliability_bins(
                current_result.predictions,
                current_result.outcomes,
                n_bins=_RELIABILITY_BINS,
                outcome=outcome,
            ):
                points.append(
                    ReliabilityPoint(
                        outcome=outcome.value,
                        bin_lower=item.lower,
                        bin_upper=item.upper,
                        count=item.count,
                        mean_predicted=item.mean_predicted,
                        observed_rate=item.observed_rate,
                    )
                )
        ece = expected_calibration_error(
            current_result.predictions,
            current_result.outcomes,
            n_bins=_RELIABILITY_BINS,
        )
        reliability_csv, reliability_png = self._reports.write_reliability(
            points, calibration=selected_calibration.value
        )

        final_model: TrainedModel = self._trainer.fit(
            feature_rows,
            feature_names=current_features,
            kind=selected_kind,
            calibration=selected_calibration,
            seed=cfg.seed,
        )
        computed_at = self._clock.now()
        run_id = f"train-{computed_at.strftime('%Y%m%dT%H%M%S%fZ')}"
        seasons = season_chronology(feature_rows)
        metadata = ModelRunMetadata(
            run_id=run_id,
            computed_at=computed_at,
            git_sha=self._environment.git_sha(),
            config_hash=_config_hash(cfg),
            seed=cfg.seed,
            feature_names=current_features,
            model_kind=selected_kind.value,
            calibration=selected_calibration.value,
            training_matches=len(feature_rows),
            training_seasons=seasons,
            fold_count=len(folds),
            selected_metrics=current_result.pooled,
            selected_folds=selected_folds,
            experiments=tuple(experiments),
            feature_decisions=tuple(feature_decisions),
            baseline_frequency=baseline_pooled,
            always_home_accuracy=always_home_accuracy,
            expected_calibration_error=ece,
            reliability_csv=reliability_csv,
            reliability_png=reliability_png,
        )
        stored = self._store.save_run(final_model, metadata)
        return TrainModelReport(
            metadata=stored.metadata,
            artifact_dir=stored.artifact_dir,
            model_path=stored.model_path,
        )

    def _evaluate_config(
        self,
        folds: tuple[SeasonFold, ...],
        *,
        feature_names: tuple[str, ...],
        kind: ModelKind,
        calibration: CalibrationMethod,
        seed: int,
    ) -> _ConfigResult:
        fold_metrics: list[MetricSummary] = []
        all_predictions: list[Probabilities] = []
        all_outcomes: list[Outcome] = []
        for fold in folds:
            model = self._trainer.fit(
                fold.train_rows,
                feature_names=feature_names,
                kind=kind,
                calibration=calibration,
                seed=seed,
            )
            predictions = tuple(model.predict_proba(fold.test_rows))
            outcomes = tuple(row.outcome for row in fold.test_rows)
            if len(predictions) != len(outcomes):
                raise RuntimeError(
                    f"trainer returned {len(predictions)} predictions for {len(outcomes)} rows"
                )
            fold_metrics.append(_metric_summary(predictions, outcomes))
            all_predictions.extend(predictions)
            all_outcomes.extend(outcomes)
        pooled_predictions = tuple(all_predictions)
        pooled_outcomes = tuple(all_outcomes)
        return _ConfigResult(
            kind=kind,
            calibration=calibration,
            feature_names=feature_names,
            fold_metrics=tuple(fold_metrics),
            pooled=_metric_summary(pooled_predictions, pooled_outcomes),
            predictions=pooled_predictions,
            outcomes=pooled_outcomes,
        )


def _metric_summary(
    predictions: tuple[Probabilities, ...], outcomes: tuple[Outcome, ...]
) -> MetricSummary:
    return MetricSummary(
        matches=len(outcomes),
        log_loss=log_loss(predictions, outcomes),
        brier=brier_score(predictions, outcomes),
        accuracy=accuracy(predictions, outcomes),
    )


def _evaluate_baselines(
    folds: tuple[SeasonFold, ...],
) -> tuple[tuple[_BaselineFold, ...], MetricSummary, float]:
    fold_baselines: list[_BaselineFold] = []
    all_predictions: list[Probabilities] = []
    all_outcomes: list[Outcome] = []
    for fold in folds:
        counts = Counter(row.outcome for row in fold.train_rows)
        total = len(fold.train_rows)
        prior = Probabilities(
            home=counts[Outcome.HOME] / total,
            draw=counts[Outcome.DRAW] / total,
            away=counts[Outcome.AWAY] / total,
        )
        predictions = tuple(prior for _ in fold.test_rows)
        outcomes = tuple(row.outcome for row in fold.test_rows)
        fold_baselines.append(
            _BaselineFold(
                metrics=_metric_summary(predictions, outcomes),
                always_home_accuracy=sum(1 for outcome in outcomes if outcome is Outcome.HOME)
                / len(outcomes),
            )
        )
        all_predictions.extend(predictions)
        all_outcomes.extend(outcomes)
    pooled_predictions = tuple(all_predictions)
    pooled_outcomes = tuple(all_outcomes)
    pooled = _metric_summary(pooled_predictions, pooled_outcomes)
    always_home_accuracy = sum(1 for outcome in pooled_outcomes if outcome is Outcome.HOME) / len(
        pooled_outcomes
    )
    return tuple(fold_baselines), pooled, always_home_accuracy


def _fold_summaries(
    result: _ConfigResult,
    folds: tuple[SeasonFold, ...],
    baselines: tuple[_BaselineFold, ...],
) -> tuple[FoldSummary, ...]:
    summaries: list[FoldSummary] = []
    for fold, metrics, baseline in zip(folds, result.fold_metrics, baselines, strict=True):
        summaries.append(
            FoldSummary(
                fold=fold.index,
                test_season=fold.test_season,
                train_matches=len(fold.train_rows),
                test_matches=len(fold.test_rows),
                log_loss=metrics.log_loss,
                brier=metrics.brier,
                accuracy=metrics.accuracy,
                frequency_log_loss=baseline.metrics.log_loss,
                frequency_brier=baseline.metrics.brier,
                frequency_accuracy=baseline.metrics.accuracy,
                home_baseline_accuracy=baseline.always_home_accuracy,
            )
        )
    return tuple(summaries)


def _experiment_summary(
    name: str,
    result: _ConfigResult,
    folds: tuple[SeasonFold, ...],
    baselines: tuple[_BaselineFold, ...],
) -> ExperimentSummary:
    return ExperimentSummary(
        name=name,
        model_kind=result.kind.value,
        calibration=result.calibration.value,
        feature_names=result.feature_names,
        pooled=result.pooled,
        folds=_fold_summaries(result, folds, baselines),
    )


def _config_hash(config: TrainModelConfig) -> str:
    payload = {
        "version": 1,
        "seed": config.seed,
        "feature_config": asdict(config.feature_config),
        "baseline_features": list(BASELINE_FEATURE_NAMES),
        "all_features": list(FEATURE_NAMES),
        "model_kinds": [kind.value for kind in _MODEL_KINDS],
        "calibrations": [method.value for method in _CALIBRATIONS],
        "feature_stages": [
            {"name": name, "features": list(features)} for name, features in _FEATURE_STAGES
        ],
        "selection": {
            "model_kind": (
                "lowest pooled walk-forward log loss at calibration=none; tie -> multinomial"
            ),
            "calibration": (
                "lowest pooled walk-forward Brier for selected kind; "
                "tie-break log loss then none/sigmoid/isotonic"
            ),
            "feature_addition": (
                "keep when pooled log loss improves by more than epsilon and "
                "more than half of folds improve"
            ),
            "epsilon": _SELECTION_EPSILON,
        },
        "reliability_bins": _RELIABILITY_BINS,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
