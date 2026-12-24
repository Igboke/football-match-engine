"""Plain data transfer objects shared by use cases, ports, and adapters."""

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from match_engine.domain.models import Fixture, Match, NewsItem, Outcome
from match_engine.domain.prediction import Prediction
from match_engine.domain.tiers import ConfidenceTier


class IngestStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class RawDownload:
    """Result of asking the data source for one league-season file."""

    url: str
    content: bytes
    raw_path: str
    from_cache: bool


@dataclass(frozen=True, slots=True)
class SeasonParseResult:
    """Outcome of parsing one raw season file into matches."""

    matches: tuple[Match, ...]
    skipped_rows: int = 0
    duplicate_rows: int = 0


@dataclass(frozen=True, slots=True)
class IngestRecord:
    """One row of the ingest log: the audit trail for resumability."""

    league_code: str
    season: str
    source_url: str
    file_sha256: str | None
    byte_size: int
    row_count: int
    missing_odds_rows: int
    status: IngestStatus
    fetched_at: datetime
    error: str | None = None
    id: int | None = None


@dataclass(frozen=True, slots=True)
class MatchCount:
    """Aggregate row count for one league-season currently stored."""

    league_code: str
    season: str
    matches: int
    missing_odds: int


@dataclass(frozen=True, slots=True)
class EloRun:
    """Audit row of one completed Elo computation."""

    id: int
    computed_at: datetime
    config_json: str
    match_count: int
    snapshot_count: int


class ModelKind(StrEnum):
    """Three-way classifier family compared in Phase 3."""

    MULTINOMIAL = "multinomial"
    ONE_VS_REST = "one_vs_rest"


class CalibrationMethod(StrEnum):
    """Probability calibration options compared by held-out Brier score."""

    NONE = "none"
    SIGMOID = "sigmoid"
    ISOTONIC = "isotonic"


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """Pooled or per-fold probability metrics on held-out matches."""

    matches: int
    log_loss: float
    brier: float
    accuracy: float


@dataclass(frozen=True, slots=True)
class FoldSummary:
    """One walk-forward fold's selected-model metrics plus baselines."""

    fold: int
    test_season: str
    train_matches: int
    test_matches: int
    log_loss: float
    brier: float
    accuracy: float
    frequency_log_loss: float
    frequency_brier: float
    frequency_accuracy: float
    home_baseline_accuracy: float


@dataclass(frozen=True, slots=True)
class ExperimentSummary:
    """One walk-forward configuration's pooled and per-fold results."""

    name: str
    model_kind: str
    calibration: str
    feature_names: tuple[str, ...]
    pooled: MetricSummary
    folds: tuple[FoldSummary, ...]


@dataclass(frozen=True, slots=True)
class FeatureDecision:
    """Recorded keep/drop decision for one candidate feature group."""

    candidate: str
    added_features: tuple[str, ...]
    previous_log_loss: float
    candidate_log_loss: float
    delta_log_loss: float
    folds_improved: int
    folds_total: int
    kept: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ReliabilityPoint:
    """One non-empty reliability bin for one outcome class (for CSV/plots)."""

    outcome: str
    bin_lower: float
    bin_upper: float
    count: int
    mean_predicted: float
    observed_rate: float


@dataclass(frozen=True, slots=True)
class ModelRunMetadata:
    """Audit record + evaluation results for one complete ``train`` run."""

    run_id: str
    computed_at: datetime
    git_sha: str
    config_hash: str
    seed: int
    feature_names: tuple[str, ...]
    model_kind: str
    calibration: str
    training_matches: int
    training_seasons: tuple[str, ...]
    fold_count: int
    selected_metrics: MetricSummary
    selected_folds: tuple[FoldSummary, ...]
    experiments: tuple[ExperimentSummary, ...]
    feature_decisions: tuple[FeatureDecision, ...]
    baseline_frequency: MetricSummary
    always_home_accuracy: float
    expected_calibration_error: float
    reliability_csv: str
    reliability_png: str


@dataclass(frozen=True, slots=True)
class StoredModelRun:
    """A metadata record together with where its artifacts live on disk."""

    metadata: ModelRunMetadata
    artifact_dir: str
    model_path: str


@dataclass(frozen=True, slots=True)
class FixtureNews:
    """Recent news items collected for both sides of one fixture."""

    home_items: tuple[NewsItem, ...]
    away_items: tuple[NewsItem, ...]


@dataclass(frozen=True, slots=True)
class LlmCompletion:
    """Raw structured-output text returned by an LLM provider client."""

    text: str
    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class SkippedFixture:
    """A fixture omitted from predictions with its actionable reason."""

    fixture: Fixture
    reason: str


@dataclass(frozen=True, slots=True)
class PredictionSheet:
    """Everything written to the prediction reports for one run."""

    generated_at: datetime
    model_run_id: str
    model_kind: str
    model_calibration: str
    model_git_sha: str
    tier_high_min: float
    tier_medium_min: float
    log_odds_per_point: float
    max_log_odds_shift: float
    predictions: tuple[Prediction, ...]
    skipped: tuple[SkippedFixture, ...]


@dataclass(frozen=True, slots=True)
class BacktestGroupSummary:
    """Pooled or grouped Policy A model metrics for one key."""

    key: str
    matches: int
    log_loss: float
    brier: float
    accuracy: float
    missing_odds: int
    average_margin: float | None


@dataclass(frozen=True, slots=True)
class BacktestFoldSummary:
    """One reconstructed walk-forward fold evaluated out of sample."""

    fold: int
    test_season: str
    train_matches: int
    matches: int
    log_loss: float
    brier: float
    accuracy: float
    missing_odds: int


@dataclass(frozen=True, slots=True)
class BacktestBet:
    """One settled 1-unit flat-stake bet from policy ``all`` or ``value``."""

    policy: str
    threshold: float | None
    match_id: str
    fixture_date: date
    league_code: str
    season: str
    home_team: str
    away_team: str
    predicted_outcome: Outcome
    predicted_probability: float
    odds: float
    fair_odds: float
    margin: float
    ev_offered: float
    ev_fair: float
    won: bool
    profit: float
    fair_profit: float
    confidence_tier: ConfidenceTier


@dataclass(frozen=True, slots=True)
class BettingSummary:
    """Aggregate results of a flat-stake betting policy over one scope."""

    matches: int
    matches_with_odds: int
    missing_odds: int
    bets: int
    wins: int
    hit_rate: float | None
    total_staked: float
    profit: float
    roi: float | None
    average_odds: float | None
    average_margin: float | None
    average_ev_offered: float | None
    average_ev_fair: float | None
    fair_profit: float
    fair_roi: float | None
    max_drawdown: float
    longest_losing_run: int


@dataclass(frozen=True, slots=True)
class BacktestBettingGroup:
    """Betting summary for one league/season/tier key."""

    key: str
    summary: BettingSummary


@dataclass(frozen=True, slots=True)
class BacktestThresholdRow:
    """Value-bet sensitivity at one EV threshold θ."""

    threshold: float
    summary: BettingSummary


@dataclass(frozen=True, slots=True)
class BacktestMarginRow:
    """Value-bet sensitivity at one hypothetical bookmaker margin."""

    margin: float
    summary: BettingSummary


@dataclass(frozen=True, slots=True)
class BacktestReport:
    """Everything written to the Phase 6 backtest reports."""

    generated_at: datetime
    model_run_id: str
    model_git_sha: str
    model_kind: str
    model_calibration: str
    feature_names: tuple[str, ...]
    policy: str
    value_threshold: float
    threshold_grid: tuple[float, ...]
    margin_grid: tuple[float, ...]
    league_codes: tuple[str, ...]
    season_labels: tuple[str, ...]
    reproduction_checked: bool
    folds: tuple[BacktestFoldSummary, ...]
    pooled: BacktestGroupSummary
    expected_calibration_error: float
    reliability_points: tuple[ReliabilityPoint, ...]
    leagues: tuple[BacktestGroupSummary, ...]
    seasons: tuple[BacktestGroupSummary, ...]
    tiers: tuple[BacktestGroupSummary, ...]
    all_pooled: BettingSummary | None
    all_leagues: tuple[BacktestBettingGroup, ...]
    value_pooled: BettingSummary | None
    value_leagues: tuple[BacktestBettingGroup, ...]
    value_seasons: tuple[BacktestBettingGroup, ...]
    value_tiers: tuple[BacktestBettingGroup, ...]
    threshold_sensitivity: tuple[BacktestThresholdRow, ...]
    margin_sensitivity: tuple[BacktestMarginRow, ...]
    bets: tuple[BacktestBet, ...]


@dataclass(frozen=True, slots=True)
class BacktestReportPaths:
    """Files written by one backtest report run."""

    summary_path: str
    csv_paths: tuple[str, ...]
    png_paths: tuple[str, ...]
