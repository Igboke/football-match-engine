"""Ports: interfaces the application layer needs from the outside world.

Concrete implementations live in ``match_engine.adapters`` and are chosen in
``match_engine.composition``. The application layer depends only on these
Protocols, so tests can pass lightweight fakes and I/O details stay swappable.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol

from match_engine.application.dtos import (
    IngestRecord,
    MatchCount,
    RawDownload,
    SeasonParseResult,
)
from match_engine.domain.models import League, Match, Season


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
