"""Ingest use case: fetch raw season files, parse, validate, and store them.

Resumability strategy (three independent layers):
1. The source adapter caches raw files on disk and downloads atomically.
2. A completed ingest record keyed by source URL + file hash lets us skip
   parsing and writing when nothing changed.
3. Deterministic match IDs + repository upserts make a repeated write harmless.
"""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

from match_engine.application.dtos import IngestRecord, IngestStatus
from match_engine.application.errors import ParseError, SelectionError, SourceError
from match_engine.application.ports import (
    Clock,
    MatchRepository,
    RawDataSource,
    SeasonFileParser,
)
from match_engine.domain.models import League, Season

T = TypeVar("T")


class OutcomeStatus(StrEnum):
    INGESTED = "ingested"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class IngestOutcome:
    """What happened for one league-season pair."""

    league_code: str
    season: str
    status: OutcomeStatus
    row_count: int = 0
    missing_odds_rows: int = 0
    message: str = ""


@dataclass(frozen=True, slots=True)
class IngestReport:
    """Per-season outcomes for one ``ingest`` run."""

    outcomes: tuple[IngestOutcome, ...]

    def count(self, status: OutcomeStatus) -> int:
        return sum(1 for outcome in self.outcomes if outcome.status is status)

    @property
    def ingested_rows(self) -> int:
        return sum(
            outcome.row_count
            for outcome in self.outcomes
            if outcome.status is OutcomeStatus.INGESTED
        )

    @property
    def has_failures(self) -> bool:
        return self.count(OutcomeStatus.FAILED) > 0


class IngestUseCase:
    """Download every configured league-season and persist new matches."""

    def __init__(
        self,
        *,
        source: RawDataSource,
        parser: SeasonFileParser,
        repository: MatchRepository,
        clock: Clock,
        leagues: Sequence[League],
        seasons: Sequence[Season],
    ) -> None:
        self._source = source
        self._parser = parser
        self._repository = repository
        self._clock = clock
        self._leagues = tuple(leagues)
        self._seasons = tuple(seasons)

    def run(
        self,
        *,
        league_codes: Sequence[str] | None = None,
        season_codes: Sequence[str] | None = None,
        force: bool = False,
    ) -> IngestReport:
        """Ingest the selected league-seasons (all configured when no filter)."""
        leagues = self._select(
            self._leagues,
            league_codes,
            kind="league code",
            keys=lambda league: (league.code,),
        )
        seasons = self._select(
            self._seasons,
            season_codes,
            kind="season",
            keys=lambda season: (season.label, season.code),
        )
        outcomes = [
            self._ingest_one(league, season, force=force)
            for league in leagues
            for season in seasons
        ]
        return IngestReport(outcomes=tuple(outcomes))

    def _select(
        self,
        items: tuple[T, ...],
        requested: Sequence[str] | None,
        *,
        kind: str,
        keys: Callable[[T], tuple[str, ...]],
    ) -> tuple[T, ...]:
        if not requested:
            return items
        selected: list[T] = []
        unknown: list[str] = []
        for value in requested:
            matches = [item for item in items if value in keys(item)]
            if not matches:
                unknown.append(value)
            for item in matches:
                if item not in selected:
                    selected.append(item)
        if unknown:
            valid = ", ".join("/".join(keys(item)) for item in items)
            raise SelectionError(f"unknown {kind}: {', '.join(unknown)} (configured: {valid})")
        return tuple(selected)

    def _ingest_one(self, league: League, season: Season, *, force: bool) -> IngestOutcome:
        url = self._source.url_for(league, season)
        try:
            download = self._source.fetch(league, season, force=force)
        except SourceError as exc:
            self._record_failure(
                league=league,
                season=season,
                url=url,
                file_sha256=None,
                byte_size=0,
                error=str(exc),
            )
            return IngestOutcome(
                league_code=league.code,
                season=season.label,
                status=OutcomeStatus.FAILED,
                message=str(exc),
            )

        file_sha256 = hashlib.sha256(download.content).hexdigest()
        if not force:
            existing = self._repository.get_completed_ingest(
                league.code, season.label, download.url, file_sha256
            )
            if existing is not None:
                return IngestOutcome(
                    league_code=league.code,
                    season=season.label,
                    status=OutcomeStatus.SKIPPED,
                    row_count=existing.row_count,
                    missing_odds_rows=existing.missing_odds_rows,
                    message="unchanged source already ingested",
                )

        try:
            parsed = self._parser.parse(
                download.content, league_code=league.code, season=season.label
            )
        except ParseError as exc:
            self._record_failure(
                league=league,
                season=season,
                url=download.url,
                file_sha256=file_sha256,
                byte_size=len(download.content),
                error=str(exc),
            )
            return IngestOutcome(
                league_code=league.code,
                season=season.label,
                status=OutcomeStatus.FAILED,
                message=str(exc),
            )

        missing_odds_rows = sum(1 for match in parsed.matches if not match.odds.is_complete)
        record = IngestRecord(
            league_code=league.code,
            season=season.label,
            source_url=download.url,
            file_sha256=file_sha256,
            byte_size=len(download.content),
            row_count=len(parsed.matches),
            missing_odds_rows=missing_odds_rows,
            status=IngestStatus.COMPLETED,
            fetched_at=self._clock.now(),
            error=None,
        )
        self._repository.save_season(league, season, parsed.matches, record)

        notes: list[str] = []
        if parsed.skipped_rows:
            notes.append(f"{parsed.skipped_rows} unplayable rows skipped")
        if parsed.duplicate_rows:
            notes.append(f"{parsed.duplicate_rows} duplicate rows collapsed")
        return IngestOutcome(
            league_code=league.code,
            season=season.label,
            status=OutcomeStatus.INGESTED,
            row_count=len(parsed.matches),
            missing_odds_rows=missing_odds_rows,
            message="; ".join(notes),
        )

    def _record_failure(
        self,
        *,
        league: League,
        season: Season,
        url: str,
        file_sha256: str | None,
        byte_size: int,
        error: str,
    ) -> None:
        self._repository.record_ingest(
            IngestRecord(
                league_code=league.code,
                season=season.label,
                source_url=url,
                file_sha256=file_sha256,
                byte_size=byte_size,
                row_count=0,
                missing_odds_rows=0,
                status=IngestStatus.FAILED,
                fetched_at=self._clock.now(),
                error=error,
            )
        )
