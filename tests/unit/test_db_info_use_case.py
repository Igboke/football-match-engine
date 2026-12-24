"""db-info use case aggregates repository data."""

from datetime import UTC, datetime

from match_engine.application.dtos import EloRun, IngestRecord, IngestStatus, MatchCount
from match_engine.application.use_cases.db_info import GetDbInfoUseCase


class StubRepository:
    def __init__(self, records: list[IngestRecord]) -> None:
        self.records = records
        self.limit_seen: int | None = None

    def schema_version(self) -> int:
        return 3

    def match_counts(self) -> tuple[MatchCount, ...]:
        return (
            MatchCount(league_code="E0", season="2023/24", matches=380, missing_odds=4),
            MatchCount(league_code="SP1", season="2023/24", matches=380, missing_odds=0),
        )

    def recent_ingests(self, limit: int = 20) -> tuple[IngestRecord, ...]:
        self.limit_seen = limit
        return tuple(self.records[:limit])


class StubRatings:
    def __init__(self, run: EloRun | None = None) -> None:
        self.run = run

    def latest_elo_run(self) -> EloRun | None:
        return self.run


def test_db_info_totals_counts_and_passes_limit() -> None:
    records = [
        IngestRecord(
            league_code="E0",
            season="2023/24",
            source_url="https://example.test/2324/E0.csv",
            file_sha256="abc",
            byte_size=100,
            row_count=380,
            missing_odds_rows=4,
            status=IngestStatus.COMPLETED,
            fetched_at=datetime(2026, 12, 24, tzinfo=UTC),
        )
    ]
    repository = StubRepository(records)
    use_case = GetDbInfoUseCase(
        repository=repository,  # type: ignore[arg-type]
        ratings=StubRatings(),  # type: ignore[arg-type]
        db_path="data/match_engine.db",
    )

    info = use_case.run(limit=5)

    assert info.db_path == "data/match_engine.db"
    assert info.schema_version == 3
    assert info.total_matches == 760
    assert len(info.counts) == 2
    assert info.recent_ingests == tuple(records)
    assert info.latest_elo_run is None
    assert repository.limit_seen == 5


def test_db_info_includes_latest_elo_run() -> None:
    run = EloRun(
        id=3,
        computed_at=datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
        config_json='{"k_factor": 20.0}',
        match_count=760,
        snapshot_count=1520,
    )
    use_case = GetDbInfoUseCase(
        repository=StubRepository([]),  # type: ignore[arg-type]
        ratings=StubRatings(run),  # type: ignore[arg-type]
        db_path="data/match_engine.db",
    )

    info = use_case.run()

    assert info.latest_elo_run == run
