"""Composition root: the only module that chooses concrete adapters.

``cli.py`` calls builders defined here; builders read typed settings and the
YAML config, construct adapters, and inject them into use cases. If a provider,
database, or model store is swapped, only this file and a new adapter change.
"""

from dataclasses import dataclass

from match_engine.adapters.ingest.football_data import FootballDataSource
from match_engine.adapters.ingest.football_data_csv import FootballDataCsvParser
from match_engine.adapters.persistence.sqlite import SqliteMatchRepository
from match_engine.adapters.system_clock import SystemClock
from match_engine.application.use_cases.db_info import GetDbInfoUseCase
from match_engine.application.use_cases.ingest import IngestUseCase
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


def build_db_info_use_case(context: AppContext) -> GetDbInfoUseCase:
    """Wire the read-only database summary use case."""
    settings = context.settings
    repository = build_match_repository(settings)
    return GetDbInfoUseCase(repository=repository, db_path=str(settings.db_path))
