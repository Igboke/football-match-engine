"""Ports: interfaces the application layer needs from the outside world.

Concrete implementations live in ``match_engine.adapters`` and are chosen in
``match_engine.composition``. The application layer depends only on these
Protocols, so tests can pass lightweight fakes and I/O details stay swappable.
"""

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Protocol

from match_engine.application.dtos import (
    BacktestReport,
    BacktestReportPaths,
    CalibrationMethod,
    EloRun,
    FixtureNews,
    IngestRecord,
    LlmCompletion,
    MatchCount,
    ModelKind,
    ModelRunMetadata,
    PredictionSheet,
    RawDownload,
    ReliabilityPoint,
    SeasonParseResult,
    StoredModelRun,
)
from match_engine.domain.elo import EloSnapshot
from match_engine.domain.features import FeatureRow, FixtureFeatureRow
from match_engine.domain.models import (
    ContextSignal,
    Fixture,
    League,
    Match,
    Probabilities,
    Season,
)
from match_engine.domain.prediction import Prediction


class Clock(Protocol):
    """Current time, injected so tests can freeze it."""

    def now(self) -> datetime:
        """Return the current timezone-aware UTC datetime."""
        ...


class RawDataSource(Protocol):
    """Provides raw source files for a league-season."""

    def url_for(self, league: League, season: Season) -> str:
        """Return the canonical source URL for a league-season file."""
        ...

    def fetch(self, league: League, season: Season, *, force: bool = False) -> RawDownload:
        """Return the raw file content, using a local cache unless ``force``."""
        ...


class SeasonFileParser(Protocol):
    """Turns the bytes of one raw season file into domain matches."""

    def parse(self, content: bytes, *, league_code: str, season: str) -> SeasonParseResult:
        """Parse and validate; raise ``ParseError`` if the file is unusable."""
        ...


class MatchRepository(Protocol):
    """Persistence boundary for matches and the ingest log."""

    def migrate(self) -> None:
        """Bring the schema up to date; safe to call repeatedly."""
        ...

    def schema_version(self) -> int:
        """Return the applied schema version (0 if not migrated)."""
        ...

    def get_completed_ingest(
        self,
        league_code: str,
        season: str,
        source_url: str,
        file_sha256: str,
    ) -> IngestRecord | None:
        """Return the latest completed ingest matching source + content hash."""
        ...

    def record_ingest(self, record: IngestRecord) -> None:
        """Append one ingest-log entry (used for failures)."""
        ...

    def save_season(
        self,
        league: League,
        season: Season,
        matches: Sequence[Match],
        record: IngestRecord,
    ) -> None:
        """Atomically upsert the league, season, matches, and completion record."""
        ...

    def match_counts(self) -> tuple[MatchCount, ...]:
        """Return stored match counts per league-season."""
        ...

    def recent_ingests(self, limit: int = 20) -> tuple[IngestRecord, ...]:
        """Return the newest ingest-log entries first."""
        ...

    def all_matches(self) -> tuple[Match, ...]:
        """Return every stored match ordered by date, league, and match_id."""
        ...


class RatingsRepository(Protocol):
    """Persistence boundary for Elo snapshots and computation runs."""

    def replace_ratings(
        self,
        snapshots: Sequence[EloSnapshot],
        *,
        computed_at: datetime,
        config_json: str,
        match_count: int,
    ) -> None:
        """Atomically replace all snapshots and append a run audit row."""
        ...

    def latest_elo_run(self) -> EloRun | None:
        """Return the newest Elo computation audit row, if any."""
        ...

    def elo_snapshots(self, league_code: str | None = None) -> tuple[EloSnapshot, ...]:
        """Return snapshots in match order, optionally limited to one league."""
        ...

    def rating_before(self, league_code: str, team: str, before: date) -> float | None:
        """Return the team's latest post-match rating strictly before ``before``."""
        ...


class TrainedModel(Protocol):
    """A fitted three-way probability model usable without knowing the library."""

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Feature columns, in the order the model expects."""
        ...

    def predict_proba(
        self, rows: Sequence[FeatureRow | FixtureFeatureRow]
    ) -> tuple[Probabilities, ...]:
        """Return one calibrated probability triple per feature row."""
        ...


class ModelTrainer(Protocol):
    """Fits a model family/calibration on one training set (used per fold)."""

    def fit(
        self,
        rows: Sequence[FeatureRow],
        *,
        feature_names: Sequence[str],
        kind: ModelKind,
        calibration: CalibrationMethod,
        seed: int,
    ) -> TrainedModel:
        """Fit scaler, classifier, and optional calibration on ``rows`` only."""
        ...


class ModelStore(Protocol):
    """Persistence boundary for fitted models and their metadata."""

    def save_run(self, model: TrainedModel, metadata: ModelRunMetadata) -> StoredModelRun:
        """Write model + metadata for one run and return their paths."""
        ...

    def latest_run(self) -> StoredModelRun | None:
        """Return the newest saved run, or ``None`` if nothing has been trained."""
        ...

    def load_model(self, run_id: str) -> TrainedModel:
        """Load the fitted model artifact for ``run_id``."""
        ...


class ReportWriter(Protocol):
    """Writes evaluation reports (reliability CSV and diagram) to disk."""

    def write_reliability(
        self,
        points: Sequence[ReliabilityPoint],
        *,
        calibration: str,
    ) -> tuple[str, str]:
        """Write the reliability CSV and PNG; return ``(csv_path, png_path)``."""
        ...


class EnvironmentInfo(Protocol):
    """Code provenance recorded in model metadata."""

    def git_sha(self) -> str:
        """Return the current git commit SHA, or a clear placeholder."""
        ...


class NewsProvider(Protocol):
    """Fetch recent news items for the home and away teams of a fixture."""

    def fetch(self, fixture: Fixture) -> FixtureNews:
        """Return normalized recent items; missing news is an empty tuple."""
        ...


class LlmClient(Protocol):
    """Provider-specific structured-JSON generation behind one narrow seam."""

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: Mapping[str, object],
        schema_name: str,
    ) -> LlmCompletion:
        """Return raw JSON text constrained by ``schema``; raise on failure."""
        ...


class ContextScorer(Protocol):
    """Turn a fixture and its news into a schema-validated context signal."""

    def score(
        self,
        fixture: Fixture,
        news: FixtureNews,
        *,
        content_hash: str,
    ) -> ContextSignal:
        """Return a validated signal; failures are handled by wrapper adapters."""
        ...


class ContextSignalRepository(Protocol):
    """Persistent cache of research signals keyed by fixture + news content."""

    def get(self, content_hash: str) -> ContextSignal | None:
        """Return the cached signal for ``content_hash``, or ``None``."""
        ...

    def save(self, fixture: Fixture, signal: ContextSignal) -> None:
        """Persist one signal (idempotent by ``signal.content_hash``)."""
        ...


class FixtureSource(Protocol):
    """Provides the upcoming fixtures a prediction run should score."""

    def load(self) -> tuple[Fixture, ...]:
        """Return fixtures in input order; raise on missing or malformed input."""
        ...


class PredictionRepository(Protocol):
    """Append-only persistence boundary for completed prediction rows."""

    def save(self, predictions: Sequence[Prediction]) -> None:
        """Append all prediction rows in one transaction."""
        ...


class PredictionReportWriter(Protocol):
    """Writes the human-readable JSON and CSV prediction sheet to disk."""

    def write(self, sheet: PredictionSheet) -> tuple[str, str]:
        """Persist the sheet atomically; return ``(json_path, csv_path)``."""
        ...


class OperationalLogger(Protocol):
    """Structured warning sink for non-fatal application observations."""

    def warning(self, event: str, **fields: object) -> None:
        """Emit one warning event with structured fields."""
        ...


class BacktestReportWriter(Protocol):
    """Writes markdown/CSV/PNG backtest reports to disk."""

    def write(self, report: BacktestReport) -> BacktestReportPaths:
        """Persist all report artifacts atomically and return their paths."""
        ...
