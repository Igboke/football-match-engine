"""Read-only database summary used by the ``db-info`` command."""

from dataclasses import dataclass

from match_engine.application.dtos import EloRun, IngestRecord, MatchCount
from match_engine.application.ports import MatchRepository, RatingsRepository


@dataclass(frozen=True, slots=True)
class DbInfo:
    """Everything ``db-info`` prints."""

    db_path: str
    schema_version: int
    total_matches: int
    counts: tuple[MatchCount, ...]
    recent_ingests: tuple[IngestRecord, ...]
    latest_elo_run: EloRun | None


class GetDbInfoUseCase:
    """Collect schema version, row counts, and recent ingest/Elo history."""

    def __init__(
        self,
        *,
        repository: MatchRepository,
        ratings: RatingsRepository,
        db_path: str,
    ) -> None:
        self._repository = repository
        self._ratings = ratings
        self._db_path = db_path

    def run(self, *, limit: int = 10) -> DbInfo:
        counts = self._repository.match_counts()
        return DbInfo(
            db_path=self._db_path,
            schema_version=self._repository.schema_version(),
            total_matches=sum(count.matches for count in counts),
            counts=counts,
            recent_ingests=self._repository.recent_ingests(limit=limit),
            latest_elo_run=self._ratings.latest_elo_run(),
        )
