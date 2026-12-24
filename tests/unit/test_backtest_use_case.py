"""Offline Phase 6 backtest use-case tests with deterministic fake folds."""

import math
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime

import pytest

from match_engine.application.dtos import (
    BacktestReportPaths,
    CalibrationMethod,
    ModelKind,
    ModelRunMetadata,
    StoredModelRun,
)
from match_engine.application.errors import (
    BacktestReproductionError,
    DataNotIngestedError,
    ModelArtifactError,
    ModelNotTrainedError,
    RatingsNotComputedError,
    SelectionError,
    TrainingDataError,
    UnknownLeagueError,
)
from match_engine.application.use_cases.backtest import (
    BacktestConfig,
    BacktestPolicy,
    BacktestUseCase,
)
from match_engine.application.use_cases.train_model import (
    TrainModelConfig,
    TrainModelUseCase,
)
from match_engine.domain.calibration import (
    brier_score,
    expected_calibration_error,
    log_loss,
)
from match_engine.domain.elo import compute_elo_history
from match_engine.domain.models import Match, Odds, Probabilities, make_match_id
from match_engine.domain.value import bookmaker_margin

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


@dataclass(frozen=True)
class FitCall:
    row_count: int
    seasons: tuple[str, ...]
    league_codes: tuple[str, ...]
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
    def __init__(
        self, feature_names: tuple[str, ...], predictions: dict[str, Probabilities]
    ) -> None:
        self._feature_names = feature_names
        self._predictions = predictions

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    def predict_proba(self, rows) -> tuple[Probabilities, ...]:
        return tuple(self._predictions[row.match_id] for row in rows)


class FakeTrainer:
    def __init__(self, predictions: dict[str, Probabilities]) -> None:
        self._predictions = predictions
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
        captured = tuple(rows)
        self.calls.append(
            FitCall(
                row_count=len(captured),
                seasons=tuple(sorted({row.season for row in captured})),
                league_codes=tuple(sorted({row.league_code for row in captured})),
                feature_names=tuple(feature_names),
                kind=kind,
                calibration=calibration,
                seed=seed,
            )
        )
        return FakeModel(tuple(feature_names), self._predictions)


class FakeStore:
    def __init__(self) -> None:
        self.metadata: ModelRunMetadata | None = None
        self.model: FakeModel | None = None

    def save_run(self, model, metadata: ModelRunMetadata) -> StoredModelRun:
        self.metadata = metadata
        self.model = model
        return StoredModelRun(
            metadata=metadata,
            artifact_dir=f"artifacts/{metadata.run_id}",
            model_path=f"artifacts/{metadata.run_id}/model.joblib",
        )

    def latest_run(self) -> StoredModelRun | None:
        if self.metadata is None:
            return None
        return StoredModelRun(
            metadata=self.metadata,
            artifact_dir=f"artifacts/{self.metadata.run_id}",
            model_path=f"artifacts/{self.metadata.run_id}/model.joblib",
        )

    def load_model(self, run_id: str) -> FakeModel:
        del run_id
        assert self.model is not None
        return self.model


@dataclass
class FakeReliabilityWriter:
    calls: int = 0

    def write_reliability(self, points, *, calibration: str) -> tuple[str, str]:
        del points, calibration
        self.calls += 1
        return ("reports/reliability.csv", "reports/reliability.png")


@dataclass
class FakeBacktestReports:
    reports: list = field(default_factory=list)

    def write(self, report):
        self.reports.append(report)
        return BacktestReportPaths(
            summary_path="reports/backtest_summary.md",
            csv_paths=("reports/backtest_folds.csv",),
            png_paths=("reports/backtest_reliability.png",),
        )


class FakeMatches:
    def __init__(self, matches: tuple[Match, ...]) -> None:
        self._matches = matches

    def all_matches(self) -> tuple[Match, ...]:
        return self._matches


class FakeRatings:
    def __init__(self, snapshots: tuple) -> None:
        self._snapshots = snapshots

    def elo_snapshots(self, league_code: str | None = None) -> tuple:
        if league_code is None:
            return self._snapshots
        return tuple(item for item in self._snapshots if item.league_code == league_code)


def _match(
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    *,
    league: str = "E0",
    season: str,
    day: date,
    odds: Odds,
) -> Match:
    return Match(
        match_id=make_match_id(league, season, day, home, away),
        league_code=league,
        season=season,
        match_date=day,
        home_team=home,
        away_team=away,
        home_goals=home_goals,
        away_goals=away_goals,
        odds=odds,
        odds_source="B365",
    )


def _main_matches() -> tuple[Match, ...]:
    matches: list[Match] = []
    for season, year in (("2021/22", 2021), ("2022/23", 2022), ("2023/24", 2023)):
        possibilities = (
            (
                "Arsenal",
                "Chelsea",
                2,
                0,
                date(year, 8, 1),
                Odds(2.0, 3.5, 4.0),
            ),
            (
                "Liverpool",
                "Everton",
                1,
                1,
                date(year, 8, 5),
                Odds(3.0, 3.2, 2.5),
            ),
            (
                "Man City",
                "Spurs",
                3,
                1,
                date(year, 8, 10),
                Odds(1.7, 4.0, 5.0),
            ),
            (
                "Leeds",
                "Wolves",
                0,
                2,
                date(year, 8, 15),
                Odds(2.4, 3.1, None if season == "2023/24" else 3.1),
            ),
        )
        for home, away, home_goals, away_goals, day, odds in possibilities:
            matches.append(
                _match(
                    home,
                    away,
                    home_goals,
                    away_goals,
                    season=season,
                    day=day,
                    odds=odds,
                )
            )
    return tuple(matches)


def _sp1_matches() -> tuple[Match, ...]:
    matches: list[Match] = []
    for season, year in (("2021/22", 2021), ("2022/23", 2022), ("2023/24", 2023)):
        for home, away, home_goals, away_goals, day in (
            ("Real Madrid", "Sevilla", 2, 0, date(year, 8, 2)),
            ("Barcelona", "Valencia", 1, 1, date(year, 8, 6)),
            ("Ath Madrid", "Villarreal", 2, 1, date(year, 8, 11)),
            ("Betis", "Sociedad", 0, 1, date(year, 8, 16)),
        ):
            matches.append(
                _match(
                    home,
                    away,
                    home_goals,
                    away_goals,
                    league="SP1",
                    season=season,
                    day=day,
                    odds=Odds(2.2, 3.3, 3.2),
                )
            )
    return tuple(matches)


def _predictions_for(matches: tuple[Match, ...]) -> dict[str, Probabilities]:
    predictions: dict[str, Probabilities] = {}
    for match in matches:
        if match.home_team == "Arsenal":
            predictions[match.match_id] = Probabilities(0.80, 0.12, 0.08)
        elif match.home_team == "Liverpool":
            predictions[match.match_id] = Probabilities(0.36, 0.40, 0.24)
        elif match.home_team == "Man City":
            predictions[match.match_id] = Probabilities(0.55, 0.30, 0.15)
        elif match.home_team == "Leeds":
            predictions[match.match_id] = Probabilities(0.42, 0.33, 0.25)
        else:
            predictions[match.match_id] = Probabilities(0.50, 0.30, 0.20)
    return predictions


@dataclass
class _Harness:
    matches: tuple[Match, ...]
    predictions: dict[str, Probabilities]
    trainer: FakeTrainer
    store: FakeStore = field(default_factory=FakeStore)
    reports: FakeBacktestReports = field(default_factory=FakeBacktestReports)
    metadata: ModelRunMetadata | None = None

    def train(self) -> ModelRunMetadata:
        ratings = compute_elo_history(self.matches).snapshots
        trains = TrainModelUseCase(
            matches=FakeMatches(self.matches),  # type: ignore[arg-type]
            ratings=FakeRatings(ratings),  # type: ignore[arg-type]
            trainer=self.trainer,  # type: ignore[arg-type]
            store=self.store,  # type: ignore[arg-type]
            reports=FakeReliabilityWriter(),  # type: ignore[arg-type]
            clock=FixedClock(),  # type: ignore[arg-type]
            environment=FixedEnvironment(),  # type: ignore[arg-type]
        )
        metadata = trains.run(TrainModelConfig(seed=7)).metadata
        self.metadata = metadata
        self.trainer.calls.clear()
        return metadata

    def backtest(
        self,
        config: BacktestConfig | None = None,
        *,
        ratings_snapshots: tuple | None = None,
    ):
        if ratings_snapshots is None:
            ratings_snapshots = compute_elo_history(self.matches).snapshots
        use_case = BacktestUseCase(
            matches=FakeMatches(self.matches),  # type: ignore[arg-type]
            ratings=FakeRatings(ratings_snapshots),  # type: ignore[arg-type]
            trainer=self.trainer,  # type: ignore[arg-type]
            store=self.store,  # type: ignore[arg-type]
            reports=self.reports,  # type: ignore[arg-type]
            clock=FixedClock(),  # type: ignore[arg-type]
        )
        return use_case.run(config)


def _harness(matches: tuple[Match, ...] | None = None) -> _Harness:
    selected = _main_matches() if matches is None else matches
    predictions = _predictions_for(selected)
    return _Harness(
        matches=selected,
        predictions=predictions,
        trainer=FakeTrainer(predictions),
    )


def _test_matches(matches: tuple[Match, ...]) -> tuple[Match, ...]:
    return tuple(match for match in matches if match.season in {"2022/23", "2023/24"})


def test_preconditions_fail_with_actionable_errors_before_fitting() -> None:
    empty = _harness(matches=())
    with pytest.raises(DataNotIngestedError, match="match-engine ingest"):
        empty.backtest()
    assert empty.trainer.calls == []

    no_ratings = _harness()
    with pytest.raises(RatingsNotComputedError, match="match-engine ratings"):
        no_ratings.backtest(ratings_snapshots=())
    assert no_ratings.trainer.calls == []

    incomplete = _harness()
    partial = tuple(match for match in incomplete.matches[:4])
    with pytest.raises(RatingsNotComputedError, match="match-engine ratings"):
        incomplete.backtest(ratings_snapshots=compute_elo_history(partial).snapshots)
    assert incomplete.trainer.calls == []

    one_season = _harness(matches=_main_matches()[:4])
    with pytest.raises(TrainingDataError, match="at least 2 seasons"):
        one_season.backtest()


def test_missing_or_broken_model_artifact_errors() -> None:
    harness = _harness()
    with pytest.raises(ModelNotTrainedError, match="match-engine train"):
        harness.backtest()
    assert harness.trainer.calls == []

    harness.train()
    assert harness.store.model is not None
    harness.store.model = FakeModel(("elo_diff",), harness.predictions)
    with pytest.raises(ModelArtifactError, match="has features"):
        harness.backtest()
    assert harness.trainer.calls == []

    harness.store.metadata = replace(harness.store.metadata, model_kind="bogus")  # type: ignore[arg-type]
    harness.store.model = FakeModel(harness.store.metadata.feature_names, harness.predictions)
    with pytest.raises(ModelArtifactError, match="unknown config"):
        harness.backtest()


def test_full_backtest_reproduces_phase3_and_computes_policy_metrics() -> None:
    harness = _harness()
    metadata = harness.train()

    run = harness.backtest()

    report = run.report
    assert run.paths.summary_path == "reports/backtest_summary.md"
    assert report.generated_at == NOW
    assert report.model_run_id == metadata.run_id
    assert report.model_git_sha == "abc123"
    assert report.model_kind == metadata.model_kind
    assert report.model_calibration == metadata.calibration
    assert report.feature_names == metadata.feature_names
    assert report.policy == "both"
    assert report.value_threshold == 0.05
    assert report.league_codes == ("E0",)
    assert report.season_labels == ("2022/23", "2023/24")
    assert report.reproduction_checked is True

    # One fold fit per selected test season; training rows only earlier
    # seasons, never a fit on all data.
    assert len(harness.trainer.calls) == 2
    assert [call.row_count for call in harness.trainer.calls] == [4, 8]
    assert [call.seasons for call in harness.trainer.calls] == [
        ("2021/22",),
        ("2021/22", "2022/23"),
    ]
    assert all(call.kind is ModelKind(metadata.model_kind) for call in harness.trainer.calls)
    assert all(
        call.calibration is CalibrationMethod(metadata.calibration)
        for call in harness.trainer.calls
    )
    assert all(call.seed == metadata.seed for call in harness.trainer.calls)
    assert all(call.feature_names == metadata.feature_names for call in harness.trainer.calls)

    # Fold and pooled Policy A metrics match Phase 3 metadata exactly.
    saved_folds = {fold.test_season: fold for fold in metadata.selected_folds}
    assert [fold.test_season for fold in report.folds] == ["2022/23", "2023/24"]
    assert [fold.fold for fold in report.folds] == [1, 2]
    assert [fold.matches for fold in report.folds] == [4, 4]
    assert [fold.train_matches for fold in report.folds] == [4, 8]
    assert [fold.missing_odds for fold in report.folds] == [0, 1]
    for actual in report.folds:
        expected = saved_folds[actual.test_season]
        assert actual.log_loss == pytest.approx(expected.log_loss)
        assert actual.brier == pytest.approx(expected.brier)
        assert actual.accuracy == pytest.approx(expected.accuracy)

    test_matches = _test_matches(harness.matches)
    predictions = tuple(harness.predictions[match.match_id] for match in test_matches)
    outcomes = tuple(match.outcome for match in test_matches)
    assert report.pooled.matches == 8
    assert report.pooled.log_loss == pytest.approx(log_loss(predictions, outcomes))
    assert report.pooled.brier == pytest.approx(brier_score(predictions, outcomes))
    assert report.pooled.missing_odds == 1
    assert report.expected_calibration_error == pytest.approx(
        expected_calibration_error(predictions, outcomes)
    )
    complete_margins = [
        bookmaker_margin(match.odds) for match in test_matches if match.odds.is_complete
    ]
    assert report.pooled.average_margin == pytest.approx(
        sum(complete_margins) / len(complete_margins)
    )
    assert report.reliability_points

    # Grouping: one league, two seasons, fixed tiers HIGH/MEDIUM/LOW.
    assert [group.key for group in report.leagues] == ["E0"]
    assert [group.key for group in report.seasons] == ["2022/23", "2023/24"]
    assert [group.key for group in report.tiers] == ["HIGH", "MEDIUM", "LOW"]
    assert [group.matches for group in report.tiers] == [2, 2, 4]
    assert [group.missing_odds for group in report.tiers] == [0, 0, 1]
    assert [group.matches for group in report.seasons] == [4, 4]
    assert [group.missing_odds for group in report.seasons] == [0, 1]

    # Policy all: 7 complete-odds matches, argmax side, 6 wins 1 loss.
    assert report.all_pooled is not None
    assert report.all_pooled.matches == 8
    assert report.all_pooled.matches_with_odds == 7
    assert report.all_pooled.missing_odds == 1
    assert report.all_pooled.bets == 7
    assert report.all_pooled.wins == 6
    assert report.all_pooled.hit_rate == pytest.approx(6 / 7)
    assert report.all_pooled.profit == pytest.approx(6.8)
    assert report.all_pooled.roi == pytest.approx(6.8 / 7)
    assert report.all_pooled.average_odds == pytest.approx((2 * 2 + 2 * 3.2 + 2 * 1.7 + 2.4) / 7)
    assert report.all_pooled.max_drawdown == pytest.approx(1.0)
    assert report.all_pooled.longest_losing_run == 1
    assert [group.key for group in report.all_leagues] == ["E0"]

    # Policy value at θ=0.05: 6 bets, 4 wins, profit 4.4 / 6.
    value = report.value_pooled
    assert value is not None
    assert value.matches == 8
    assert value.matches_with_odds == 7
    assert value.missing_odds == 1
    assert value.bets == 6
    assert value.wins == 4
    assert value.hit_rate == pytest.approx(4 / 6)
    assert value.profit == pytest.approx(4.4)
    assert value.roi == pytest.approx(4.4 / 6)
    assert value.average_odds == pytest.approx((2 * 2.0 + 2 * 3.2 + 2 * 4.0) / 6)
    assert value.average_ev_offered == pytest.approx((2 * 0.6 + 2 * 0.28 + 2 * 0.2) / 6)
    assert value.max_drawdown == pytest.approx(1.0)
    assert value.longest_losing_run == 1

    arsenal_margin = 1 / 2.0 + 1 / 3.5 + 1 / 4.0
    liverpool_margin = 1 / 3.0 + 1 / 3.2 + 1 / 2.5
    expected_fair_profit = 2 * (2.0 * arsenal_margin - 1) + 2 * (3.2 * liverpool_margin - 1) - 2
    assert value.fair_profit == pytest.approx(expected_fair_profit)
    assert value.fair_roi == pytest.approx(expected_fair_profit / 6)
    assert value.fair_roi > value.roi

    assert [group.key for group in report.value_leagues] == ["E0"]
    assert [group.key for group in report.value_seasons] == ["2022/23", "2023/24"]
    assert [group.key for group in report.value_tiers] == ["HIGH", "MEDIUM", "LOW"]
    assert [group.summary.bets for group in report.value_seasons] == [3, 3]
    assert [group.summary.profit for group in report.value_seasons] == pytest.approx([2.2, 2.2])
    assert [group.summary.bets for group in report.value_tiers] == [2, 2, 2]
    assert [group.summary.wins for group in report.value_tiers] == [2, 0, 2]
    assert [group.summary.profit for group in report.value_tiers] == pytest.approx([2.0, -2.0, 4.4])

    # Sensitivity grids: θ=0/0.02 also admit the tiny-edge losing Leeds draw.
    assert [row.threshold for row in report.threshold_sensitivity] == [0.0, 0.02, 0.05, 0.10]
    assert [row.summary.bets for row in report.threshold_sensitivity] == [7, 7, 6, 6]
    assert report.threshold_sensitivity[0].summary.profit == pytest.approx(3.4)
    assert report.threshold_sensitivity[0].summary.longest_losing_run == 2
    assert [row.margin for row in report.margin_sensitivity] == [
        0.0,
        0.025,
        0.05,
        0.075,
        0.10,
        0.15,
    ]
    assert report.margin_sensitivity[0].summary.bets == 7
    assert report.margin_sensitivity[-1].summary.bets == 4
    assert report.margin_sensitivity[0].summary.average_margin == pytest.approx(0.0)
    assert report.margin_sensitivity[-1].summary.average_margin == pytest.approx(0.15)

    # Reported individual bets: all policy first then value primary; no
    # sensitivity-only or hypothetical-margin bets leak in.
    policies = {bet.policy for bet in report.bets}
    assert policies == {"all", "value"}
    assert len([bet for bet in report.bets if bet.policy == "all"]) == 7
    assert len([bet for bet in report.bets if bet.policy == "value"]) == 6
    assert all(bet.threshold == 0.05 for bet in report.bets if bet.policy == "value")
    assert [bet.fixture_date for bet in report.bets if bet.policy == "value"] == sorted(
        bet.fixture_date for bet in report.bets if bet.policy == "value"
    )
    assert harness.reports.reports == [report]


def test_policy_selection_and_reconstructed_fold_scope() -> None:
    harness = _harness()
    harness.train()

    value_only = harness.backtest(BacktestConfig(policy=BacktestPolicy.VALUE)).report
    assert value_only.all_pooled is None
    assert value_only.all_leagues == ()
    assert value_only.value_pooled is not None
    assert {bet.policy for bet in value_only.bets} == {"value"}

    all_only = harness.backtest(BacktestConfig(policy=BacktestPolicy.ALL)).report
    assert all_only.value_pooled is None
    assert all_only.value_leagues == ()
    assert all_only.threshold_sensitivity == ()
    assert all_only.margin_sensitivity == ()
    assert {bet.policy for bet in all_only.bets} == {"all"}


def test_reproduction_mismatch_raises_actionable_error() -> None:
    harness = _harness()
    metadata = harness.train()
    assert harness.store.metadata is not None
    bad_folds = (
        replace(metadata.selected_folds[0], log_loss=metadata.selected_folds[0].log_loss + 0.5),
    ) + metadata.selected_folds[1:]
    harness.store.metadata = replace(metadata, selected_folds=bad_folds)

    with pytest.raises(BacktestReproductionError, match="match-engine train"):
        harness.backtest()


def test_league_filter_restricts_evaluation_not_training() -> None:
    matches = _main_matches() + _sp1_matches()
    harness = _harness(matches=matches)
    metadata = harness.train()
    full = harness.backtest()
    assert full.report.reproduction_checked is True
    assert full.report.pooled.matches == 16
    assert full.report.league_codes == ("E0", "SP1")

    harness.trainer.calls.clear()
    filtered = harness.backtest(BacktestConfig(league_codes=("SP1",)))

    assert filtered.report.reproduction_checked is False
    assert filtered.report.league_codes == ("SP1",)
    assert filtered.report.season_labels == ("2022/23", "2023/24")
    assert filtered.report.pooled.matches == 8
    assert [group.key for group in filtered.report.leagues] == ["SP1"]
    # Training fold rows still contain both leagues and all earlier seasons.
    assert [(call.row_count, call.league_codes) for call in harness.trainer.calls] == [
        (8, ("E0", "SP1")),
        (16, ("E0", "SP1")),
    ]
    assert all(call.kind is ModelKind(metadata.model_kind) for call in harness.trainer.calls)

    with pytest.raises(UnknownLeagueError, match="unknown league"):
        harness.backtest(BacktestConfig(league_codes=("XX",)))


def test_season_filter_and_invalid_selection() -> None:
    harness = _harness()
    metadata = harness.train()

    selected = harness.backtest(BacktestConfig(season_labels=("2023/24",)))

    assert selected.report.reproduction_checked is True
    assert selected.report.season_labels == ("2023/24",)
    assert [fold.test_season for fold in selected.report.folds] == ["2023/24"]
    assert selected.report.pooled.matches == 4
    assert len(harness.trainer.calls) == 1
    assert harness.trainer.calls[0].seasons == ("2021/22", "2022/23")
    assert harness.trainer.calls[0].feature_names == metadata.feature_names

    with pytest.raises(SelectionError, match="not evaluable"):
        harness.backtest(BacktestConfig(season_labels=("2021/22",)))
    with pytest.raises(SelectionError, match="not evaluable"):
        harness.backtest(BacktestConfig(season_labels=("2099/00",)))


def test_config_validates_thresholds_and_margins() -> None:
    with pytest.raises(ValueError, match="value_threshold"):
        BacktestConfig(value_threshold=-0.01)
    with pytest.raises(ValueError, match="value_threshold"):
        BacktestConfig(value_threshold=math.nan)
    with pytest.raises(ValueError, match="threshold_grid"):
        BacktestConfig(threshold_grid=(0.0, -0.1))
    with pytest.raises(ValueError, match="margin_grid"):
        BacktestConfig(margin_grid=(0.0, math.inf))
