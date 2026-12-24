"""Walk-forward train and evaluate use cases with lightweight fakes."""

import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import pytest

from match_engine.application.dtos import (
    CalibrationMethod,
    ModelKind,
    ModelRunMetadata,
    StoredModelRun,
)
from match_engine.application.errors import (
    DataNotIngestedError,
    ModelArtifactError,
    ModelNotTrainedError,
    RatingsNotComputedError,
    TrainingDataError,
)
from match_engine.application.use_cases.evaluate_model import EvaluateModelUseCase
from match_engine.application.use_cases.train_model import (
    TrainModelConfig,
    TrainModelUseCase,
)
from match_engine.domain.calibration import brier_score, log_loss
from match_engine.domain.elo import compute_elo_history
from match_engine.domain.features import (
    BASELINE_FEATURE_NAMES,
    ELO_FEATURES,
    FORM_FEATURES,
    FeatureRow,
)
from match_engine.domain.models import Match, Odds, Outcome, Probabilities, make_match_id

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


@dataclass(frozen=True)
class FitCall:
    row_count: int
    seasons: tuple[str, ...]
    feature_names: tuple[str, ...]
    kind: ModelKind
    calibration: CalibrationMethod
    seed: int


class FixedClock:
    def now(self) -> datetime:
        return NOW


class FixedEnvironment:
    def git_sha(self) -> str:
        return "abc123"


class FakeModel:
    def __init__(self, feature_names: tuple[str, ...], predictor) -> None:
        self._feature_names = feature_names
        self._predictor = predictor

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    def predict_proba(self, rows) -> tuple[Probabilities, ...]:
        return tuple(self._predictor(row) for row in rows)


class FakeTrainer:
    def __init__(self, predictor) -> None:
        self._predictor = predictor
        self.calls: list[FitCall] = []

    def fit(
        self,
        rows,
        *,
        feature_names,
        kind: ModelKind,
        calibration: CalibrationMethod,
        seed: int,
    ) -> FakeModel:
        names = tuple(feature_names)
        captured_rows = tuple(rows)
        seasons = tuple(sorted({row.season for row in captured_rows}))
        self.calls.append(
            FitCall(
                row_count=len(captured_rows),
                seasons=seasons,
                feature_names=names,
                kind=kind,
                calibration=calibration,
                seed=seed,
            )
        )
        return FakeModel(
            names,
            lambda row: self._predictor(row, names, kind, calibration),
        )


class FakeStore:
    def __init__(self) -> None:
        self.saved: list[tuple[FakeModel, ModelRunMetadata]] = []
        self.models: dict[str, FakeModel] = {}

    def save_run(self, model: FakeModel, metadata: ModelRunMetadata) -> StoredModelRun:
        self.saved.append((model, metadata))
        self.models[metadata.run_id] = model
        return StoredModelRun(
            metadata=metadata,
            artifact_dir=f"artifacts/{metadata.run_id}",
            model_path=f"artifacts/{metadata.run_id}/model.joblib",
        )

    def latest_run(self) -> StoredModelRun | None:
        if not self.saved:
            return None
        _, metadata = self.saved[-1]
        return StoredModelRun(
            metadata=metadata,
            artifact_dir=f"artifacts/{metadata.run_id}",
            model_path=f"artifacts/{metadata.run_id}/model.joblib",
        )

    def load_model(self, run_id: str) -> FakeModel:
        return self.models[run_id]


@dataclass
class FakeReports:
    points: tuple = ()
    calibration: str | None = None
    calls: int = 0

    def write_reliability(self, points, *, calibration: str) -> tuple[str, str]:
        self.points = tuple(points)
        self.calibration = calibration
        self.calls += 1
        return ("reports/reliability.csv", "reports/reliability.png")


@dataclass
class FakeMatches:
    matches: tuple[Match, ...] = ()

    def all_matches(self) -> tuple[Match, ...]:
        return self.matches


@dataclass
class FakeRatings:
    snapshots: tuple = ()

    def elo_snapshots(self, league_code: str | None = None) -> tuple:
        if league_code is None:
            return self.snapshots
        return tuple(s for s in self.snapshots if s.league_code == league_code)


@dataclass
class _Harness:
    matches: tuple[Match, ...]
    snapshots: tuple
    trainer: FakeTrainer = field(default_factory=lambda: FakeTrainer(_default_predictor))
    store: FakeStore = field(default_factory=FakeStore)
    reports: FakeReports = field(default_factory=FakeReports)

    def use_case(self) -> TrainModelUseCase:
        return TrainModelUseCase(
            matches=FakeMatches(self.matches),  # type: ignore[arg-type]
            ratings=FakeRatings(self.snapshots),  # type: ignore[arg-type]
            trainer=self.trainer,  # type: ignore[arg-type]
            store=self.store,  # type: ignore[arg-type]
            reports=self.reports,  # type: ignore[arg-type]
            clock=FixedClock(),  # type: ignore[arg-type]
            environment=FixedEnvironment(),  # type: ignore[arg-type]
        )


def _match(
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    *,
    season: str,
    day: date,
) -> Match:
    return Match(
        match_id=make_match_id("E0", season, day, home, away),
        league_code="E0",
        season=season,
        match_date=day,
        home_team=home,
        away_team=away,
        home_goals=home_goals,
        away_goals=away_goals,
        odds=Odds(2.0, 3.4, 4.1),
        odds_source="B365",
    )


def _seasons() -> tuple[Match, ...]:
    """Three seasons of identical 2H/1D/1A fixtures (4 matches each)."""
    matches: list[Match] = []
    for season, year in (("2021/22", 2021), ("2022/23", 2022), ("2023/24", 2023)):
        fixtures = (
            ("Arsenal", "Chelsea", 2, 0, date(year, 8, 1)),
            ("Liverpool", "Everton", 1, 1, date(year, 8, 5)),
            ("Man City", "Spurs", 3, 1, date(year, 8, 10)),
            ("Leeds", "Wolves", 0, 2, date(year, 8, 15)),
        )
        for home, away, home_goals, away_goals, day in fixtures:
            matches.append(
                _match(
                    home,
                    away,
                    home_goals,
                    away_goals,
                    season=season,
                    day=day,
                )
            )
    return tuple(matches)


def _harness(matches: tuple[Match, ...] | None = None) -> _Harness:
    selected = _seasons() if matches is None else matches
    snapshots = compute_elo_history(selected).snapshots
    return _Harness(matches=selected, snapshots=snapshots)


def _default_predictor(
    row: FeatureRow,
    feature_names: tuple[str, ...],
    kind: ModelKind,
    calibration: CalibrationMethod,
) -> Probabilities:
    if kind is ModelKind.ONE_VS_REST:
        return Probabilities(0.4, 0.3, 0.3)
    if calibration is CalibrationMethod.NONE:
        return Probabilities(0.45, 0.28, 0.27)
    if calibration is CalibrationMethod.ISOTONIC:
        return Probabilities(0.52, 0.24, 0.24)
    # Selected calibration branch: form improves, rest is neutral, shots hurt.
    if "home_sot_form_for5" in feature_names:
        return Probabilities(0.45, 0.28, 0.27)
    if "home_form_gf5" in feature_names:
        return Probabilities(0.5, 0.25, 0.25)
    return Probabilities(0.4, 0.3, 0.3)


def test_empty_database_raises_before_touching_ratings() -> None:
    harness = _harness(matches=())
    harness.snapshots = ()

    with pytest.raises(DataNotIngestedError, match="match-engine ingest"):
        harness.use_case().run()

    assert harness.trainer.calls == []
    assert harness.store.saved == []


def test_missing_ratings_raise_actionable_error() -> None:
    harness = _harness()
    harness.snapshots = ()

    with pytest.raises(RatingsNotComputedError, match="match-engine ratings"):
        harness.use_case().run()

    assert harness.trainer.calls == []


def test_incomplete_ratings_raise_actionable_error() -> None:
    matches = _seasons()[:2]
    snapshots = compute_elo_history(matches[:1]).snapshots
    harness = _Harness(matches=matches, snapshots=snapshots)

    with pytest.raises(RatingsNotComputedError, match="match-engine ratings"):
        harness.use_case().run()

    assert harness.trainer.calls == []


def test_single_season_raises_actionable_training_data_error() -> None:
    matches = _seasons()[:4]
    snapshots = compute_elo_history(matches).snapshots
    harness = _Harness(matches=matches, snapshots=snapshots)

    with pytest.raises(TrainingDataError, match="at least 2 seasons"):
        harness.use_case().run()

    assert harness.trainer.calls == []


def test_full_walk_forward_run_records_experiments_and_saves_selected_model() -> None:
    harness = _harness()

    report = harness.use_case().run()

    metadata = report.metadata
    assert report.artifact_dir == f"artifacts/{metadata.run_id}"
    assert report.model_path == f"artifacts/{metadata.run_id}/model.joblib"
    assert metadata.run_id == "train-20261224T120000000000Z"
    assert metadata.computed_at == NOW
    assert metadata.git_sha == "abc123"
    assert metadata.seed == 42
    assert len(metadata.config_hash) == 64
    assert metadata.model_kind == "multinomial"
    assert metadata.calibration == "sigmoid"
    assert metadata.feature_names == ELO_FEATURES + FORM_FEATURES
    assert metadata.training_matches == 12
    assert metadata.training_seasons == ("2021/22", "2022/23", "2023/24")
    assert metadata.fold_count == 2

    exact_log_loss = 1.5 * math.log(2.0)
    selected = metadata.selected_metrics
    assert selected.matches == 8
    assert selected.log_loss == pytest.approx(exact_log_loss)
    assert selected.brier == pytest.approx(0.625)
    assert selected.accuracy == pytest.approx(0.5)
    assert metadata.expected_calibration_error == pytest.approx(0.0)

    assert [fold.fold for fold in metadata.selected_folds] == [1, 2]
    assert [fold.test_season for fold in metadata.selected_folds] == [
        "2022/23",
        "2023/24",
    ]
    assert [fold.train_matches for fold in metadata.selected_folds] == [4, 8]
    assert [fold.test_matches for fold in metadata.selected_folds] == [4, 4]
    for fold in metadata.selected_folds:
        assert fold.log_loss == pytest.approx(exact_log_loss)
        assert fold.brier == pytest.approx(0.625)
        assert fold.accuracy == pytest.approx(0.5)
        assert fold.frequency_log_loss == pytest.approx(exact_log_loss)
        assert fold.frequency_brier == pytest.approx(0.625)
        assert fold.frequency_accuracy == pytest.approx(0.5)
        assert fold.home_baseline_accuracy == pytest.approx(0.5)
    baseline = metadata.baseline_frequency
    assert baseline.matches == 8
    assert baseline.log_loss == pytest.approx(exact_log_loss)
    assert baseline.brier == pytest.approx(0.625)
    assert baseline.accuracy == pytest.approx(0.5)
    assert metadata.always_home_accuracy == pytest.approx(0.5)

    names = [experiment.name for experiment in metadata.experiments]
    assert names == [
        "model=multinomial,calibration=none",
        "model=multinomial,calibration=sigmoid",
        "model=multinomial,calibration=isotonic",
        "model=one_vs_rest,calibration=none",
        "model=one_vs_rest,calibration=sigmoid",
        "model=one_vs_rest,calibration=isotonic",
        "features=elo_only",
        "features=recent_form",
        "features=rest_days",
        "features=shots_on_target_form",
    ]
    by_name = {experiment.name: experiment for experiment in metadata.experiments}
    multinomial_none = by_name["model=multinomial,calibration=none"].pooled
    ovr_none = by_name["model=one_vs_rest,calibration=none"].pooled
    expected_ovr_log_loss = -(0.5 * math.log(0.4) + 0.25 * math.log(0.3) + 0.25 * math.log(0.3))
    expected_multinomial_none_log_loss = -(
        0.5 * math.log(0.45) + 0.25 * math.log(0.28) + 0.25 * math.log(0.27)
    )
    assert multinomial_none.log_loss == pytest.approx(expected_multinomial_none_log_loss)
    assert ovr_none.log_loss == pytest.approx(expected_ovr_log_loss)
    assert multinomial_none.log_loss < ovr_none.log_loss
    assert by_name["model=multinomial,calibration=sigmoid"].pooled.brier == pytest.approx(0.625)
    # lowest Brier among multinomial calibrations is sigmoid
    assert by_name["model=multinomial,calibration=isotonic"].pooled.brier == pytest.approx(0.6256)
    assert by_name["model=multinomial,calibration=none"].pooled.brier == pytest.approx(0.6288)

    decisions = metadata.feature_decisions
    assert [decision.candidate for decision in decisions] == [
        "recent_form",
        "rest_days",
        "shots_on_target_form",
    ]
    assert [decision.kept for decision in decisions] == [True, False, False]
    assert decisions[0].delta_log_loss == pytest.approx(exact_log_loss - expected_ovr_log_loss)
    assert decisions[0].folds_improved == 2
    assert decisions[0].folds_total == 2
    assert decisions[0].reason.startswith("kept: pooled log loss improved")
    assert decisions[1].delta_log_loss == pytest.approx(0.0)
    assert decisions[1].folds_improved == 0
    assert decisions[1].reason.startswith("dropped: pooled log loss did not improve")
    assert decisions[2].delta_log_loss > 0.0
    assert decisions[2].reason.startswith("dropped: pooled log loss did not improve")

    # 6 configs x 2 folds + elo_only 2 + recent_form 2 + rest_days 0 (cached,
    # same feature set as the baseline matrix config) + shots 2 + final fit 1.
    assert len(harness.trainer.calls) == 19
    # Fold fits alternate between training on season 1 only and seasons 1-2;
    # the final fit sees all three seasons.
    expected_fold_pattern = {
        (4, ("2021/22",)),
        (8, ("2021/22", "2022/23")),
    }
    fold_calls = harness.trainer.calls[:-1]
    assert {(call.row_count, call.seasons) for call in fold_calls} == expected_fold_pattern
    assert sum(1 for call in fold_calls if call.row_count == 4) == 9
    assert sum(1 for call in fold_calls if call.row_count == 8) == 9
    assert (
        by_name["features=rest_days"].pooled
        == by_name["model=multinomial,calibration=sigmoid"].pooled
    )
    final_call = harness.trainer.calls[-1]
    assert final_call.row_count == 12
    assert final_call.seasons == ("2021/22", "2022/23", "2023/24")
    assert final_call.feature_names == metadata.feature_names
    assert final_call.kind is ModelKind.MULTINOMIAL
    assert final_call.calibration is CalibrationMethod.SIGMOID
    assert all(call.seed == 42 for call in harness.trainer.calls)

    assert len(harness.store.saved) == 1
    saved_model, saved_metadata = harness.store.saved[0]
    assert saved_metadata is metadata
    assert saved_model.feature_names == metadata.feature_names
    assert metadata.reliability_csv == "reports/reliability.csv"
    assert metadata.reliability_png == "reports/reliability.png"
    assert harness.reports.calls == 1
    assert harness.reports.calibration == "sigmoid"
    assert {point.outcome for point in harness.reports.points} == {"home", "draw", "away"}
    assert [point.count for point in harness.reports.points] == [8, 8, 8]


def test_same_config_is_deterministic_and_seed_changes_config_hash() -> None:
    first = _harness().use_case().run(TrainModelConfig())
    second = _harness().use_case().run(TrainModelConfig())
    other_seed = _harness().use_case().run(TrainModelConfig(seed=7))

    assert first.metadata.config_hash == second.metadata.config_hash
    assert first.metadata.config_hash != other_seed.metadata.config_hash
    assert first.metadata.selected_metrics == second.metadata.selected_metrics
    assert first.metadata.experiments == second.metadata.experiments
    assert first.metadata.feature_decisions == second.metadata.feature_decisions


def _majority_predictor(
    row: FeatureRow,
    feature_names: tuple[str, ...],
    kind: ModelKind,
    calibration: CalibrationMethod,
) -> Probabilities:
    if kind is ModelKind.ONE_VS_REST:
        return Probabilities(0.4, 0.3, 0.3)
    if calibration is CalibrationMethod.SIGMOID:
        return Probabilities(0.4, 0.3, 0.3)
    if calibration is CalibrationMethod.ISOTONIC:
        return Probabilities(0.45, 0.28, 0.27)
    # calibration=none, multinomial
    if feature_names == BASELINE_FEATURE_NAMES:
        return Probabilities(0.5, 0.25, 0.25)
    if feature_names == ELO_FEATURES + FORM_FEATURES:
        if row.season == "2022/23":
            return Probabilities(0.5, 0.25, 0.25)
        return Probabilities(0.45, 0.28, 0.27)
    # elo-only and any other candidate feature set behave like elo-only.
    if row.season == "2022/23":
        return Probabilities(0.25, 0.375, 0.375)
    return Probabilities(0.5, 0.25, 0.25)


def test_candidate_must_improve_majority_of_folds_even_when_pooled_improves() -> None:
    harness = _harness()
    harness.trainer = FakeTrainer(_majority_predictor)

    metadata = harness.use_case().run().metadata

    assert metadata.model_kind == "multinomial"
    assert metadata.calibration == "none"
    assert metadata.feature_names == ELO_FEATURES
    recent_form = metadata.feature_decisions[0]
    assert recent_form.candidate == "recent_form"
    assert recent_form.kept is False
    assert recent_form.delta_log_loss < 0.0
    assert recent_form.folds_improved == 1
    assert recent_form.folds_total == 2
    assert "only 1/2 folds improved" in recent_form.reason

    # Recompute pooled metrics from the same fixed predictions to check the delta.
    test_outcomes = [Outcome.HOME, Outcome.DRAW, Outcome.HOME, Outcome.AWAY] * 2
    current = [Probabilities(0.25, 0.375, 0.375) for _ in range(4)] + [
        Probabilities(0.5, 0.25, 0.25) for _ in range(4)
    ]
    candidate = [Probabilities(0.5, 0.25, 0.25) for _ in range(4)] + [
        Probabilities(0.45, 0.28, 0.27) for _ in range(4)
    ]
    expected_delta = log_loss(candidate, test_outcomes) - log_loss(current, test_outcomes)
    assert expected_delta < 0.0
    assert recent_form.delta_log_loss == pytest.approx(expected_delta)
    assert recent_form.previous_log_loss == pytest.approx(log_loss(current, test_outcomes))
    assert recent_form.candidate_log_loss == pytest.approx(log_loss(candidate, test_outcomes))
    assert brier_score(candidate, test_outcomes) > 0.0

    rest_days = metadata.feature_decisions[1]
    assert rest_days.candidate == "rest_days"
    assert rest_days.kept is False
    assert rest_days.delta_log_loss == pytest.approx(0.0)
    assert metadata.feature_decisions[2].candidate == "shots_on_target_form"
    assert metadata.feature_decisions[2].kept is False


def test_evaluate_without_a_saved_run_raises_actionable_error() -> None:
    use_case = EvaluateModelUseCase(store=FakeStore())  # type: ignore[arg-type]

    with pytest.raises(ModelNotTrainedError, match="match-engine train"):
        use_case.run()


def test_evaluate_returns_the_latest_saved_run() -> None:
    harness = _harness()
    harness.use_case().run()
    latest = harness.store.saved[-1][1]

    stored = EvaluateModelUseCase(store=harness.store).run()  # type: ignore[arg-type]

    assert stored.metadata is latest
    assert stored.artifact_dir == f"artifacts/{latest.run_id}"
    assert stored.model_path == f"artifacts/{latest.run_id}/model.joblib"


class _BrokenStore:
    def __init__(self, stored: StoredModelRun, model: object) -> None:
        self._stored = stored
        self._model = model

    def latest_run(self) -> StoredModelRun:
        return self._stored

    def load_model(self, run_id: str) -> object:
        if isinstance(self._model, Exception):
            raise self._model
        return self._model


class _WrongFeaturesModel:
    feature_names = ("elo_diff",)

    def predict_proba(self, rows):
        return ()


def _stored_run() -> StoredModelRun:
    harness = _harness()
    report = harness.use_case().run()
    return StoredModelRun(
        metadata=report.metadata,
        artifact_dir=report.artifact_dir,
        model_path=report.model_path,
    )


def test_evaluate_wraps_unreadable_model_artifact() -> None:
    stored = _stored_run()
    use_case = EvaluateModelUseCase(
        store=_BrokenStore(stored, OSError("missing model.joblib"))  # type: ignore[arg-type]
    )

    with pytest.raises(ModelArtifactError, match="could not load model artifact"):
        use_case.run()


def test_evaluate_rejects_model_whose_features_disagree_with_metadata() -> None:
    stored = _stored_run()
    use_case = EvaluateModelUseCase(
        store=_BrokenStore(stored, _WrongFeaturesModel())  # type: ignore[arg-type]
    )

    with pytest.raises(ModelArtifactError, match="has features"):
        use_case.run()
