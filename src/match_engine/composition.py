"""Composition root: the only module that chooses concrete adapters.

``cli.py`` calls builders defined here; builders read typed settings and the
YAML config, construct adapters, and inject them into use cases. If a provider,
database, or model store is swapped, only this file and a new adapter change.
"""

from dataclasses import dataclass

from match_engine.adapters.ingest.football_data import FootballDataSource
from match_engine.adapters.ingest.football_data_csv import FootballDataCsvParser
from match_engine.adapters.models.joblib_store import JoblibModelStore
from match_engine.adapters.models.sklearn_trainer import SklearnModelTrainer
from match_engine.adapters.persistence.sqlite import (
    SqliteMatchRepository,
    SqliteRatingsRepository,
)
from match_engine.adapters.reporting.reliability import FileReportWriter
from match_engine.adapters.system_clock import SystemClock
from match_engine.adapters.system_info import SystemInfo
from match_engine.application.use_cases.compute_ratings import ComputeRatingsUseCase
from match_engine.application.use_cases.db_info import GetDbInfoUseCase
from match_engine.application.use_cases.evaluate_model import EvaluateModelUseCase
from match_engine.application.use_cases.ingest import IngestUseCase
from match_engine.application.use_cases.train_model import TrainModelUseCase
from match_engine.config.leagues import load_leagues_config
from match_engine.config.settings import Settings, get_settings


@dataclass(frozen=True, slots=True)
class AppContext:
    """Everything a CLI command needs, wired and ready."""

    settings: Settings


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
        repository=build_match_repository(settings),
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
    repository = build_match_repository(settings)
    return GetDbInfoUseCase(
        repository=repository,
        ratings=build_ratings_repository(settings),
        db_path=str(settings.db_path),
    )


def build_ratings_use_case(context: AppContext) -> ComputeRatingsUseCase:
    """Wire the Elo use case: repository for matches + snapshots, system clock."""
    settings = context.settings
    repository = build_match_repository(settings)
    return ComputeRatingsUseCase(
        matches=repository,
        ratings=build_ratings_repository(settings),
        clock=SystemClock(),
    )


def build_train_model_use_case(context: AppContext) -> TrainModelUseCase:
    """Wire walk-forward training with SQLite, sklearn, joblib, and reports."""
    settings = context.settings
    return TrainModelUseCase(
        matches=build_match_repository(settings),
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
