"""Composition root: the only module that chooses concrete adapters.

``cli.py`` calls builders defined here; builders read typed settings and the
YAML config, construct adapters, and inject them into use cases. If a provider,
database, or model store is swapped, only this file and a new adapter change.
"""

from dataclasses import dataclass
from pathlib import Path

from match_engine.adapters.fixtures.file_source import FileFixtureSource
from match_engine.adapters.ingest.football_data import FootballDataSource
from match_engine.adapters.ingest.football_data_csv import FootballDataCsvParser
from match_engine.adapters.llm.fallback import FallbackContextScorer
from match_engine.adapters.llm.gemini import GeminiLlmClient
from match_engine.adapters.llm.null import NullContextScorer
from match_engine.adapters.llm.scorer import LlmContextScorer
from match_engine.adapters.models.joblib_store import JoblibModelStore
from match_engine.adapters.models.sklearn_trainer import SklearnModelTrainer
from match_engine.adapters.news.rss import RssNewsProvider
from match_engine.adapters.persistence.sqlite import (
    SqliteContextSignalRepository,
    SqliteMatchRepository,
    SqlitePredictionRepository,
    SqliteRatingsRepository,
)
from match_engine.adapters.reporting.backtest import FileBacktestReportWriter
from match_engine.adapters.reporting.predictions import FilePredictionReportWriter
from match_engine.adapters.reporting.reliability import FileReportWriter
from match_engine.adapters.system_clock import SystemClock
from match_engine.adapters.system_info import SystemInfo
from match_engine.adapters.system_logger import StructlogLogger
from match_engine.application.errors import SelectionError, UnknownLlmProviderError
from match_engine.application.ports import ContextScorer
from match_engine.application.use_cases.backtest import (
    BacktestConfig,
    BacktestPolicy,
    BacktestUseCase,
)
from match_engine.application.use_cases.compute_ratings import ComputeRatingsUseCase
from match_engine.application.use_cases.db_info import GetDbInfoUseCase
from match_engine.application.use_cases.evaluate_model import EvaluateModelUseCase
from match_engine.application.use_cases.ingest import IngestUseCase
from match_engine.application.use_cases.predict import PredictUseCase
from match_engine.application.use_cases.research_context import ResearchContextUseCase
from match_engine.application.use_cases.train_model import TrainModelUseCase
from match_engine.config.leagues import load_leagues_config
from match_engine.config.settings import Settings, get_settings


@dataclass(slots=True)
class AppContext:
    """Everything a CLI command needs, wired and ready."""

    settings: Settings
    _matches: SqliteMatchRepository | None = None

    def match_repository(self) -> SqliteMatchRepository:
        """Return one migrated match repository shared by this command run."""
        if self._matches is None:
            self._matches = build_match_repository(self.settings)
        return self._matches


def build_context(settings: Settings | None = None) -> AppContext:
    """Build the application context from settings."""
    return AppContext(settings=settings or get_settings())


def build_match_repository(settings: Settings) -> SqliteMatchRepository:
    """Create the SQLite repository and ensure the schema is current."""
    repository = SqliteMatchRepository(settings.db_path)
    repository.migrate()
    return repository


def build_ingest_use_case(context: AppContext) -> IngestUseCase:
    """Wire the ingest use case with football-data adapters and storage."""
    settings = context.settings
    config = load_leagues_config(settings.leagues_config_path)
    source = FootballDataSource(
        base_url=config.source.base_url,
        raw_dir=settings.raw_dir,
        timeout_seconds=config.source.timeout_seconds,
        max_retries=config.source.max_retries,
        backoff_base_seconds=config.source.backoff_base_seconds,
    )
    parser = FootballDataCsvParser(
        primary_bookmaker=config.odds.primary_bookmaker,
        average_bookmaker=config.odds.average,
    )
    return IngestUseCase(
        source=source,
        parser=parser,
        repository=context.match_repository(),
        clock=SystemClock(),
        leagues=config.leagues,
        seasons=config.seasons,
    )


def build_ratings_repository(settings: Settings) -> SqliteRatingsRepository:
    """Create the SQLite repository for Elo snapshots and run audits."""
    return SqliteRatingsRepository(settings.db_path)


def build_db_info_use_case(context: AppContext) -> GetDbInfoUseCase:
    """Wire the read-only database summary use case."""
    settings = context.settings
    return GetDbInfoUseCase(
        repository=context.match_repository(),
        ratings=build_ratings_repository(settings),
        db_path=str(settings.db_path),
    )


def build_ratings_use_case(context: AppContext) -> ComputeRatingsUseCase:
    """Wire the Elo use case: repository for matches + snapshots, system clock."""
    settings = context.settings
    return ComputeRatingsUseCase(
        matches=context.match_repository(),
        ratings=build_ratings_repository(settings),
        clock=SystemClock(),
    )


def build_train_model_use_case(context: AppContext) -> TrainModelUseCase:
    """Wire walk-forward training with SQLite, sklearn, joblib, and reports."""
    settings = context.settings
    return TrainModelUseCase(
        matches=context.match_repository(),
        ratings=build_ratings_repository(settings),
        trainer=SklearnModelTrainer(),
        store=JoblibModelStore(settings.artifacts_dir),
        reports=FileReportWriter(settings.reports_dir),
        clock=SystemClock(),
        environment=SystemInfo(),
    )


def build_evaluate_model_use_case(context: AppContext) -> EvaluateModelUseCase:
    """Wire evaluation metadata lookup against the artifacts directory."""
    return EvaluateModelUseCase(
        store=JoblibModelStore(context.settings.artifacts_dir),
    )


def build_context_signal_repository(
    settings: Settings, *, matches: SqliteMatchRepository | None = None
) -> SqliteContextSignalRepository:
    """Ensure the schema is current and return the signal cache repository."""
    if matches is None:
        build_match_repository(settings)
    return SqliteContextSignalRepository(settings.db_path)


def build_context_scorer(settings: Settings) -> ContextScorer:
    """Select the LLM scorer adapter from settings; no key -> neutral null scorer."""
    provider = settings.llm_provider.strip().lower() or "gemini"
    clock = SystemClock()
    if provider in {"none", "null"}:
        return NullContextScorer(clock=clock)
    if provider != "gemini":
        raise UnknownLlmProviderError(
            f"unknown LLM provider {settings.llm_provider!r}; supported: gemini, none"
        )
    api_key = (
        settings.gemini_api_key.get_secret_value().strip()
        if settings.gemini_api_key is not None
        else ""
    )
    if not api_key:
        return NullContextScorer(clock=clock)
    primary = LlmContextScorer(
        llm=GeminiLlmClient(api_key=api_key, model=settings.llm_model),
        clock=clock,
    )
    return FallbackContextScorer(
        primary=primary,
        fallback=NullContextScorer(clock=clock),
        clock=clock,
    )


def build_research_context_use_case(context: AppContext) -> ResearchContextUseCase:
    """Wire RSS news, signal cache, and configured LLM scorer for ``context``."""
    settings = context.settings
    return ResearchContextUseCase(
        news=RssNewsProvider(raw_dir=settings.raw_dir / "news"),
        signals=build_context_signal_repository(settings, matches=context.match_repository()),
        scorer=build_context_scorer(settings),
    )


def build_prediction_repository(
    settings: Settings, *, matches: SqliteMatchRepository | None = None
) -> SqlitePredictionRepository:
    """Ensure schema v4 is applied and return the prediction repository."""
    if matches is None:
        build_match_repository(settings)
    return SqlitePredictionRepository(settings.db_path)


def build_predict_use_case(context: AppContext, *, fixtures_path: Path) -> PredictUseCase:
    """Wire the Phase 5 prediction pipeline around an existing fixture file."""
    settings = context.settings
    return PredictUseCase(
        fixtures=FileFixtureSource(fixtures_path),
        matches=context.match_repository(),
        ratings=build_ratings_repository(settings),
        models=JoblibModelStore(settings.artifacts_dir),
        context=build_research_context_use_case(context),
        predictions=build_prediction_repository(settings, matches=context.match_repository()),
        reports=FilePredictionReportWriter(settings.reports_dir),
        clock=SystemClock(),
        logger=StructlogLogger(),
    )


def resolve_backtest_config(
    context: AppContext,
    *,
    league_codes: tuple[str, ...] = (),
    season_inputs: tuple[str, ...] = (),
    policy: BacktestPolicy = BacktestPolicy.BOTH,
) -> BacktestConfig:
    """Resolve season labels/codes from config and build a backtest config."""
    settings = context.settings
    resolved_seasons: list[str] = []
    if season_inputs:
        config = load_leagues_config(settings.leagues_config_path)
        labels = tuple(season.label for season in config.seasons)
        labels_set = set(labels)
        code_to_label = {season.code: season.label for season in config.seasons}
        unknown: list[str] = []
        for raw in season_inputs:
            term = raw.strip()
            if not term:
                continue
            if term in labels_set:
                resolved_seasons.append(term)
            elif term in code_to_label:
                resolved_seasons.append(code_to_label[term])
            else:
                unknown.append(term)
        if unknown:
            raise SelectionError(
                f"unknown season(s): {', '.join(unknown)} (configured: {', '.join(labels)})"
            )
    return BacktestConfig(
        league_codes=tuple(dict.fromkeys(code.strip() for code in league_codes if code.strip())),
        season_labels=tuple(dict.fromkeys(resolved_seasons)),
        policy=policy,
    )


def build_backtest_use_case(context: AppContext) -> BacktestUseCase:
    """Wire the Phase 6 backtest around SQLite, sklearn, joblib, and reports."""
    settings = context.settings
    return BacktestUseCase(
        matches=context.match_repository(),
        ratings=build_ratings_repository(settings),
        trainer=SklearnModelTrainer(),
        store=JoblibModelStore(settings.artifacts_dir),
        reports=FileBacktestReportWriter(settings.reports_dir),
        clock=SystemClock(),
    )
