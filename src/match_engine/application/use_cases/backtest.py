"""Out-of-sample backtest and evaluation (Phase 6, decisions D-004/D-008).

Rebuilds the Phase 3 walk-forward fold models from saved metadata config and
seed (never the refit-on-all-seasons artifact), evaluates Policy A model
metrics, simulates fixed-stake betting policies at historical B365 odds,
compares offered odds with margin-normalized fair odds, runs threshold/margin
sensitivity grids, and hands one complete report to the report writer.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from match_engine.application.dtos import (
    BacktestBet,
    BacktestBettingGroup,
    BacktestFoldSummary,
    BacktestGroupSummary,
    BacktestMarginRow,
    BacktestReport,
    BacktestReportPaths,
    BacktestThresholdRow,
    BettingSummary,
    CalibrationMethod,
    MetricSummary,
    ModelKind,
    ModelRunMetadata,
    ReliabilityPoint,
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
from match_engine.application.ports import (
    BacktestReportWriter,
    Clock,
    MatchRepository,
    ModelStore,
    ModelTrainer,
    RatingsRepository,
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
    FeatureRow,
    build_feature_rows,
    feature_index,
)
from match_engine.domain.models import Match, Odds, Outcome, Probabilities
from match_engine.domain.tiers import (
    ConfidenceTier,
    assign_confidence_tier,
    predicted_outcome,
)
from match_engine.domain.validation import build_season_folds
from match_engine.domain.value import (
    BetResult,
    bookmaker_margin,
    expected_value,
    fair_decimal_odds,
    fair_probabilities,
    odds_for_margin,
    select_value_pick,
    simulate_flat_bets,
)

_RELIABILITY_BINS = 10
_REPRO_TOLERANCE = 1e-9
_DEFAULT_THRESHOLD_GRID: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10)
_DEFAULT_MARGIN_GRID: tuple[float, ...] = (0.0, 0.025, 0.05, 0.075, 0.10, 0.15)
_TIER_ORDER: tuple[ConfidenceTier, ...] = (
    ConfidenceTier.HIGH,
    ConfidenceTier.MEDIUM,
    ConfidenceTier.LOW,
)
_OUTCOMES: tuple[Outcome, ...] = (Outcome.HOME, Outcome.DRAW, Outcome.AWAY)


class BacktestPolicy(StrEnum):
    """Betting policies simulated by the backtest (D-004/D-008)."""

    ALL = "all"
    VALUE = "value"
    BOTH = "both"


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Reproducible Phase 6 inputs (θ and grids are fixed defaults)."""

    league_codes: tuple[str, ...] = ()
    season_labels: tuple[str, ...] = ()
    policy: BacktestPolicy = BacktestPolicy.BOTH
    value_threshold: float = 0.05
    threshold_grid: tuple[float, ...] = _DEFAULT_THRESHOLD_GRID
    margin_grid: tuple[float, ...] = _DEFAULT_MARGIN_GRID

    def __post_init__(self) -> None:
        if not math.isfinite(self.value_threshold) or self.value_threshold < 0.0:
            raise ValueError("value_threshold must be finite and >= 0")
        if any(not math.isfinite(value) or value < 0.0 for value in self.threshold_grid):
            raise ValueError("threshold_grid values must be finite and >= 0")
        if any(not math.isfinite(value) or value < 0.0 for value in self.margin_grid):
            raise ValueError("margin_grid values must be finite and >= 0")


@dataclass(frozen=True, slots=True)
class BacktestRunReport:
    """Backtest report plus the paths written by the report adapter."""

    report: BacktestReport
    paths: BacktestReportPaths


@dataclass(frozen=True, slots=True)
class _EvaluatedMatch:
    row: FeatureRow
    match: Match
    probabilities: Probabilities
    tier: ConfidenceTier

    @property
    def fixture_date(self) -> date:
        return self.match.match_date


class BacktestUseCase:
    """Run the fixed out-of-sample backtest and write the full report."""

    def __init__(
        self,
        *,
        matches: MatchRepository,
        ratings: RatingsRepository,
        trainer: ModelTrainer,
        store: ModelStore,
        reports: BacktestReportWriter,
        clock: Clock,
    ) -> None:
        self._matches = matches
        self._ratings = ratings
        self._trainer = trainer
        self._store = store
        self._reports = reports
        self._clock = clock

    def run(self, config: BacktestConfig | None = None) -> BacktestRunReport:
        """Evaluate fold models, simulate policies, write reports, return them."""
        cfg = config if config is not None else BacktestConfig()
        matches = self._matches.all_matches()
        if not matches:
            raise DataNotIngestedError(
                "no matches stored; run 'match-engine ingest' before backtest"
            )
        snapshots = self._ratings.elo_snapshots()
        if not snapshots:
            raise RatingsNotComputedError(
                "no Elo ratings stored; run 'match-engine ratings' before backtest"
            )
        try:
            feature_rows = build_feature_rows(matches, snapshots)
        except MissingEloSnapshotError as exc:
            raise RatingsNotComputedError(
                f"stored Elo ratings are incomplete ({exc}); "
                "run 'match-engine ratings' before backtest"
            ) from exc
        folds = build_season_folds(feature_rows)
        if not folds:
            raise TrainingDataError(
                "need at least 2 seasons of matches for walk-forward backtesting; "
                "ingest more seasons first"
            )
        metadata = self._load_metadata()
        kind, calibration = _metadata_config(metadata)

        known_leagues = sorted({match.league_code for match in matches})
        league_filter = _resolve_leagues(cfg.league_codes, known_leagues)
        league_filter_set = set(league_filter)
        leagues_filtered = bool(league_filter) and league_filter_set != set(known_leagues)

        evaluable_seasons = tuple(fold.test_season for fold in folds)
        selected_seasons = _resolve_seasons(cfg.season_labels, evaluable_seasons)
        selected_season_set = set(selected_seasons)
        selected_folds = tuple(fold for fold in folds if fold.test_season in selected_season_set)
        if not selected_folds:  # pragma: no cover - resolve rejects empty selection
            raise SelectionError(
                f"no evaluable seasons selected (evaluable: {', '.join(evaluable_seasons)})"
            )

        matches_by_id = {match.match_id: match for match in matches}
        evaluated: list[_EvaluatedMatch] = []
        fold_summaries: list[BacktestFoldSummary] = []
        full_fold_metrics: dict[str, MetricSummary] = {}
        for fold in selected_folds:
            model = self._trainer.fit(
                fold.train_rows,
                feature_names=metadata.feature_names,
                kind=kind,
                calibration=calibration,
                seed=metadata.seed,
            )
            predictions = tuple(model.predict_proba(fold.test_rows))
            if len(predictions) != len(fold.test_rows):
                raise RuntimeError(
                    f"trainer returned {len(predictions)} predictions "
                    f"for {len(fold.test_rows)} rows"
                )
            full_outcomes = tuple(row.outcome for row in fold.test_rows)
            full_fold_metrics[fold.test_season] = _metric_summary(predictions, full_outcomes)
            fold_evaluated: list[_EvaluatedMatch] = []
            for row, probability in zip(fold.test_rows, predictions, strict=True):
                match = matches_by_id.get(row.match_id)
                if match is None:
                    raise RuntimeError(f"feature row {row.match_id} has no stored match")
                if leagues_filtered and match.league_code not in league_filter_set:
                    continue
                item = _EvaluatedMatch(
                    row=row,
                    match=match,
                    probabilities=probability,
                    tier=assign_confidence_tier(probability),
                )
                fold_evaluated.append(item)
            evaluated.extend(fold_evaluated)
            fold_metrics = _metric_summary(
                tuple(item.probabilities for item in fold_evaluated),
                tuple(item.match.outcome for item in fold_evaluated),
            )
            fold_summaries.append(
                BacktestFoldSummary(
                    fold=fold.index,
                    test_season=fold.test_season,
                    train_matches=len(fold.train_rows),
                    matches=fold_metrics.matches,
                    log_loss=fold_metrics.log_loss,
                    brier=fold_metrics.brier,
                    accuracy=fold_metrics.accuracy,
                    missing_odds=sum(
                        1 for item in fold_evaluated if not item.match.odds.is_complete
                    ),
                )
            )

        reproduction_checked = self._check_reproduction(
            metadata,
            cfg=cfg,
            leagues_filtered=leagues_filtered,
            evaluable_seasons=evaluable_seasons,
            selected_seasons=selected_seasons,
            full_fold_metrics=full_fold_metrics,
            evaluated=evaluated,
        )

        ordered = sorted(
            evaluated,
            key=lambda item: (
                item.fixture_date,
                item.match.league_code,
                item.match.home_team,
                item.match.away_team,
                item.match.match_id,
            ),
        )
        pooled_predictions = tuple(item.probabilities for item in ordered)
        pooled_outcomes = tuple(item.match.outcome for item in ordered)
        pooled = _group_summary("pooled", ordered)
        ece = expected_calibration_error(
            pooled_predictions, pooled_outcomes, n_bins=_RELIABILITY_BINS
        )
        reliability_points = _reliability_points(pooled_predictions, pooled_outcomes)

        season_order = tuple(dict.fromkeys(fold.test_season for fold in selected_folds))
        league_order = sorted({item.match.league_code for item in ordered})
        leagues = tuple(
            _group_summary(
                code,
                tuple(item for item in ordered if item.match.league_code == code),
            )
            for code in league_order
        )
        seasons = tuple(
            _group_summary(
                label,
                tuple(item for item in ordered if item.row.season == label),
            )
            for label in season_order
        )
        tiers = tuple(
            _group_summary(
                tier.value,
                tuple(item for item in ordered if item.tier is tier),
            )
            for tier in _TIER_ORDER
            if any(item.tier is tier for item in ordered)
        )

        all_pooled: BettingSummary | None = None
        all_leagues: tuple[BacktestBettingGroup, ...] = ()
        value_pooled: BettingSummary | None = None
        value_leagues: tuple[BacktestBettingGroup, ...] = ()
        value_seasons: tuple[BacktestBettingGroup, ...] = ()
        value_tiers: tuple[BacktestBettingGroup, ...] = ()
        threshold_rows: tuple[BacktestThresholdRow, ...] = ()
        margin_rows: tuple[BacktestMarginRow, ...] = ()
        report_bets: list[BacktestBet] = []

        if cfg.policy in (BacktestPolicy.ALL, BacktestPolicy.BOTH):
            all_bets = _build_all_bets(ordered)
            all_pooled = _betting_summary(ordered, all_bets)
            all_leagues = tuple(
                BacktestBettingGroup(
                    key=code,
                    summary=_betting_summary(
                        tuple(item for item in ordered if item.match.league_code == code),
                        tuple(bet for bet in all_bets if bet.league_code == code),
                    ),
                )
                for code in league_order
            )
            report_bets.extend(all_bets)

        if cfg.policy in (BacktestPolicy.VALUE, BacktestPolicy.BOTH):
            value_bets = _build_value_bets(ordered, cfg.value_threshold)
            value_pooled = _betting_summary(ordered, value_bets)
            value_leagues = tuple(
                BacktestBettingGroup(
                    key=code,
                    summary=_betting_summary(
                        tuple(item for item in ordered if item.match.league_code == code),
                        tuple(bet for bet in value_bets if bet.league_code == code),
                    ),
                )
                for code in league_order
            )
            value_seasons = tuple(
                BacktestBettingGroup(
                    key=label,
                    summary=_betting_summary(
                        tuple(item for item in ordered if item.row.season == label),
                        tuple(bet for bet in value_bets if bet.season == label),
                    ),
                )
                for label in season_order
            )
            value_tiers = tuple(
                BacktestBettingGroup(
                    key=tier.value,
                    summary=_betting_summary(
                        tuple(item for item in ordered if item.tier is tier),
                        tuple(bet for bet in value_bets if bet.confidence_tier is tier),
                    ),
                )
                for tier in _TIER_ORDER
                if any(item.tier is tier for item in ordered)
            )
            threshold_rows = tuple(
                BacktestThresholdRow(
                    threshold=threshold,
                    summary=_betting_summary(ordered, _build_value_bets(ordered, threshold)),
                )
                for threshold in cfg.threshold_grid
            )
            margin_rows = tuple(
                BacktestMarginRow(
                    margin=margin,
                    summary=_betting_summary(
                        ordered,
                        _build_margin_bets(ordered, margin, cfg.value_threshold),
                        average_margin_override=margin,
                    ),
                )
                for margin in cfg.margin_grid
            )
            report_bets.extend(value_bets)

        report = BacktestReport(
            generated_at=self._clock.now(),
            model_run_id=metadata.run_id,
            model_git_sha=metadata.git_sha,
            model_kind=metadata.model_kind,
            model_calibration=metadata.calibration,
            feature_names=metadata.feature_names,
            policy=cfg.policy.value,
            value_threshold=cfg.value_threshold,
            threshold_grid=cfg.threshold_grid,
            margin_grid=cfg.margin_grid,
            league_codes=tuple(league_order),
            season_labels=season_order,
            reproduction_checked=reproduction_checked,
            folds=tuple(fold_summaries),
            pooled=pooled,
            expected_calibration_error=ece,
            reliability_points=reliability_points,
            leagues=leagues,
            seasons=seasons,
            tiers=tiers,
            all_pooled=all_pooled,
            all_leagues=all_leagues,
            value_pooled=value_pooled,
            value_leagues=value_leagues,
            value_seasons=value_seasons,
            value_tiers=value_tiers,
            threshold_sensitivity=threshold_rows,
            margin_sensitivity=margin_rows,
            bets=tuple(report_bets),
        )
        paths = self._reports.write(report)
        return BacktestRunReport(report=report, paths=paths)

    def _load_metadata(self) -> ModelRunMetadata:
        stored = self._store.latest_run()
        if stored is None:
            raise ModelNotTrainedError(
                "no trained model found; run 'match-engine train' before backtest"
            )
        run_id = stored.metadata.run_id
        try:
            model = self._store.load_model(run_id)
        except Exception as exc:  # noqa: BLE001 - wrap any artifact read failure
            raise ModelArtifactError(
                f"could not load model artifact for run {run_id} "
                f"({exc}); retrain with 'match-engine train'"
            ) from exc
        if tuple(model.feature_names) != stored.metadata.feature_names:
            raise ModelArtifactError(
                f"model artifact for run {run_id} has features "
                f"{tuple(model.feature_names)!r}, expected "
                f"{stored.metadata.feature_names!r}; retrain with 'match-engine train'"
            )
        return stored.metadata

    def _check_reproduction(
        self,
        metadata: ModelRunMetadata,
        *,
        cfg: BacktestConfig,
        leagues_filtered: bool,
        evaluable_seasons: tuple[str, ...],
        selected_seasons: tuple[str, ...],
        full_fold_metrics: dict[str, MetricSummary],
        evaluated: Sequence[_EvaluatedMatch],
    ) -> bool:
        if leagues_filtered:
            return False
        saved_folds = {fold.test_season: fold for fold in metadata.selected_folds}
        for season in selected_seasons:
            saved = saved_folds.get(season)
            if saved is None:
                raise BacktestReproductionError(
                    f"backtest fold {season} is not present in saved model run "
                    f"{metadata.run_id}; retrain with 'match-engine train'"
                )
            actual = full_fold_metrics[season]
            if actual.matches != saved.test_matches:
                raise BacktestReproductionError(
                    f"fold {season} has {actual.matches} test matches but saved "
                    f"model run {metadata.run_id} evaluated {saved.test_matches}; "
                    "retrain with 'match-engine train'"
                )
            _assert_reproduces(
                f"fold {season} log_loss", actual.log_loss, saved.log_loss, metadata.run_id
            )
            _assert_reproduces(f"fold {season} brier", actual.brier, saved.brier, metadata.run_id)
            _assert_reproduces(
                f"fold {season} accuracy", actual.accuracy, saved.accuracy, metadata.run_id
            )
        all_seasons_selected = set(selected_seasons) == set(evaluable_seasons)
        if all_seasons_selected:
            if len(selected_seasons) != metadata.fold_count:
                raise BacktestReproductionError(
                    f"backtest has {len(selected_seasons)} folds but saved model run "
                    f"{metadata.run_id} has {metadata.fold_count}; "
                    "retrain with 'match-engine train'"
                )
            pooled_metrics = _metric_summary(
                tuple(item.probabilities for item in evaluated),
                tuple(item.match.outcome for item in evaluated),
            )
            expected = metadata.selected_metrics
            if pooled_metrics.matches != expected.matches:
                raise BacktestReproductionError(
                    f"pooled backtest has {pooled_metrics.matches} matches but saved "
                    f"model run {metadata.run_id} evaluated {expected.matches}; "
                    "retrain with 'match-engine train'"
                )
            _assert_reproduces(
                "pooled log_loss",
                pooled_metrics.log_loss,
                expected.log_loss,
                metadata.run_id,
            )
            _assert_reproduces(
                "pooled brier", pooled_metrics.brier, expected.brier, metadata.run_id
            )
            _assert_reproduces(
                "pooled accuracy",
                pooled_metrics.accuracy,
                expected.accuracy,
                metadata.run_id,
            )
        return True


def _metadata_config(metadata: ModelRunMetadata) -> tuple[ModelKind, CalibrationMethod]:
    try:
        kind = ModelKind(metadata.model_kind)
        calibration = CalibrationMethod(metadata.calibration)
    except ValueError as exc:
        raise ModelArtifactError(
            f"saved model run {metadata.run_id} has unknown config "
            f"({metadata.model_kind!r}, {metadata.calibration!r}); "
            "retrain with 'match-engine train'"
        ) from exc
    for name in metadata.feature_names:
        try:
            feature_index(name)
        except Exception as exc:  # noqa: BLE001 - normalize unknown feature artifact
            raise ModelArtifactError(
                f"saved model run {metadata.run_id} references unknown feature "
                f"{name!r}; retrain with 'match-engine train'"
            ) from exc
    return kind, calibration


def _resolve_leagues(requested: tuple[str, ...], known: list[str]) -> tuple[str, ...]:
    if not requested:
        return ()
    normalized = tuple(dict.fromkeys(code.strip() for code in requested if code.strip()))
    unknown = [code for code in normalized if code not in known]
    if unknown:
        raise UnknownLeagueError(
            f"unknown league code(s) for backtest: {', '.join(unknown)} "
            f"(stored: {', '.join(known)})"
        )
    return normalized


def _resolve_seasons(requested: tuple[str, ...], evaluable: tuple[str, ...]) -> tuple[str, ...]:
    if not requested:
        return evaluable
    normalized = tuple(dict.fromkeys(label.strip() for label in requested if label.strip()))
    if not normalized:
        return evaluable
    unknown = [label for label in normalized if label not in evaluable]
    if unknown:
        raise SelectionError(
            f"season(s) not evaluable in backtest: {', '.join(unknown)} "
            f"(evaluable: {', '.join(evaluable)}; first season is warm-up only)"
        )
    return normalized


def _assert_reproduces(label: str, actual: float, expected: float, run_id: str) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=_REPRO_TOLERANCE):
        raise BacktestReproductionError(
            f"{label} {actual:.10f} does not match saved model run {run_id} "
            f"({expected:.10f}); retrain with 'match-engine train'"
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


def _group_summary(key: str, rows: Sequence[_EvaluatedMatch]) -> BacktestGroupSummary:
    predictions = tuple(item.probabilities for item in rows)
    outcomes = tuple(item.match.outcome for item in rows)
    metrics = _metric_summary(predictions, outcomes)
    margins = [bookmaker_margin(item.match.odds) for item in rows if item.match.odds.is_complete]
    return BacktestGroupSummary(
        key=key,
        matches=metrics.matches,
        log_loss=metrics.log_loss,
        brier=metrics.brier,
        accuracy=metrics.accuracy,
        missing_odds=len(rows) - len(margins),
        average_margin=sum(margins) / len(margins) if margins else None,
    )


def _reliability_points(
    predictions: tuple[Probabilities, ...], outcomes: tuple[Outcome, ...]
) -> tuple[ReliabilityPoint, ...]:
    points: list[ReliabilityPoint] = []
    for outcome in _OUTCOMES:
        for item in reliability_bins(
            predictions,
            outcomes,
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
    return tuple(points)


def _build_all_bets(rows: Sequence[_EvaluatedMatch]) -> tuple[BacktestBet, ...]:
    bets: list[BacktestBet] = []
    for item in rows:
        if not item.match.odds.is_complete:
            continue
        odds = item.match.odds
        pick = predicted_outcome(item.probabilities)
        probability = item.probabilities.probability(pick)
        price = _price_for(odds, pick)
        fair_price = _fair_price_for(odds, pick)
        margin = bookmaker_margin(odds)
        won = pick is item.match.outcome
        bets.append(
            BacktestBet(
                policy="all",
                threshold=None,
                match_id=item.match.match_id,
                fixture_date=item.match.match_date,
                league_code=item.match.league_code,
                season=item.match.season,
                home_team=item.match.home_team,
                away_team=item.match.away_team,
                predicted_outcome=pick,
                predicted_probability=probability,
                odds=price,
                fair_odds=fair_price,
                margin=margin,
                ev_offered=expected_value(probability, price),
                ev_fair=expected_value(probability, fair_price),
                won=won,
                profit=price - 1.0 if won else -1.0,
                fair_profit=fair_price - 1.0 if won else -1.0,
                confidence_tier=item.tier,
            )
        )
    return tuple(bets)


def _build_value_bets(rows: Sequence[_EvaluatedMatch], threshold: float) -> tuple[BacktestBet, ...]:
    bets: list[BacktestBet] = []
    for item in rows:
        if not item.match.odds.is_complete:
            continue
        pick = select_value_pick(item.probabilities, item.match.odds, threshold=threshold)
        if pick is None:
            continue
        won = pick.outcome is item.match.outcome
        bets.append(
            BacktestBet(
                policy="value",
                threshold=threshold,
                match_id=item.match.match_id,
                fixture_date=item.match.match_date,
                league_code=item.match.league_code,
                season=item.match.season,
                home_team=item.match.home_team,
                away_team=item.match.away_team,
                predicted_outcome=pick.outcome,
                predicted_probability=pick.probability,
                odds=pick.odds,
                fair_odds=pick.fair_odds,
                margin=pick.margin,
                ev_offered=pick.ev_offered,
                ev_fair=pick.ev_fair,
                won=won,
                profit=pick.odds - 1.0 if won else -1.0,
                fair_profit=pick.fair_odds - 1.0 if won else -1.0,
                confidence_tier=item.tier,
            )
        )
    return tuple(bets)


def _build_margin_bets(
    rows: Sequence[_EvaluatedMatch], margin: float, threshold: float
) -> tuple[BacktestBet, ...]:
    bets: list[BacktestBet] = []
    for item in rows:
        if not item.match.odds.is_complete:
            continue
        fair = fair_probabilities(item.match.odds)
        hypothetical = odds_for_margin(fair, margin)
        pick = select_value_pick(item.probabilities, hypothetical, threshold=threshold)
        if pick is None:
            continue
        won = pick.outcome is item.match.outcome
        bets.append(
            BacktestBet(
                policy="value_margin",
                threshold=threshold,
                match_id=item.match.match_id,
                fixture_date=item.match.match_date,
                league_code=item.match.league_code,
                season=item.match.season,
                home_team=item.match.home_team,
                away_team=item.match.away_team,
                predicted_outcome=pick.outcome,
                predicted_probability=pick.probability,
                odds=pick.odds,
                fair_odds=pick.fair_odds,
                margin=pick.margin,
                ev_offered=pick.ev_offered,
                ev_fair=pick.ev_fair,
                won=won,
                profit=pick.odds - 1.0 if won else -1.0,
                fair_profit=pick.fair_odds - 1.0 if won else -1.0,
                confidence_tier=item.tier,
            )
        )
    return tuple(bets)


def _price_for(odds: Odds, outcome: Outcome) -> float:
    if outcome is Outcome.HOME:
        price = odds.home
    elif outcome is Outcome.DRAW:
        price = odds.draw
    else:
        price = odds.away
    if price is None:  # pragma: no cover - caller checked completeness
        raise ValueError("odds are incomplete")
    return price


def _fair_price_for(odds: Odds, outcome: Outcome) -> float:
    prices = fair_decimal_odds(odds)
    return prices[outcome.class_index]


def _betting_summary(
    rows: Sequence[_EvaluatedMatch],
    bets: Sequence[BacktestBet],
    *,
    average_margin_override: float | None = None,
) -> BettingSummary:
    eligible = sum(1 for item in rows if item.match.odds.is_complete)
    margins = [bookmaker_margin(item.match.odds) for item in rows if item.match.odds.is_complete]
    average_margin = (
        average_margin_override
        if average_margin_override is not None
        else (sum(margins) / len(margins) if margins else None)
    )
    stats = simulate_flat_bets(tuple(BetResult(odds=bet.odds, won=bet.won) for bet in bets))
    fair_profit = sum(bet.fair_profit for bet in bets)
    total_staked = stats.total_staked
    return BettingSummary(
        matches=len(rows),
        matches_with_odds=eligible,
        missing_odds=len(rows) - eligible,
        bets=stats.bets,
        wins=stats.wins,
        hit_rate=stats.hit_rate,
        total_staked=total_staked,
        profit=stats.profit,
        roi=stats.roi,
        average_odds=stats.average_odds,
        average_margin=average_margin,
        average_ev_offered=(sum(bet.ev_offered for bet in bets) / len(bets) if bets else None),
        average_ev_fair=(sum(bet.ev_fair for bet in bets) / len(bets) if bets else None),
        fair_profit=fair_profit,
        fair_roi=fair_profit / total_staked if total_staked > 0.0 else None,
        max_drawdown=stats.max_drawdown,
        longest_losing_run=stats.longest_losing_run,
    )
