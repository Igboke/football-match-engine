"""Plain data transfer objects shared by use cases, ports, and adapters."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from match_engine.domain.models import Match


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
