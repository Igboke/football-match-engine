"""End-to-end ingest test: real source adapter, parser, repository, and DB.

Uses an in-memory HTTP transport (no network) with committed fixture CSVs.
Covers the three resumability layers and recovery after a mid-run failure.
"""

from datetime import UTC, datetime
from pathlib import Path

import httpx

from match_engine.adapters.ingest.football_data import FootballDataSource
from match_engine.adapters.ingest.football_data_csv import FootballDataCsvParser
from match_engine.adapters.persistence.sqlite import SqliteMatchRepository
from match_engine.application.dtos import IngestStatus, MatchCount
from match_engine.application.use_cases.ingest import (
    IngestUseCase,
    OutcomeStatus,
)
from match_engine.domain.models import League, Season

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "football_data"
BASE = "https://example.test/mmz4281"
E0_URL = f"{BASE}/2324/E0.csv"
SP1_URL = f"{BASE}/2324/SP1.csv"
E0 = League(code="E0", name="English Premier League", country="England")
SP1 = League(code="SP1", name="Spanish La Liga", country="Spain")
SEASON = Season(label="2023/24", code="2324")
NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


class FixedClock:
    def now(self) -> datetime:
        return NOW


class Router:
    """Deterministic fake network: maps URL -> response or exception, counts calls."""

    def __init__(self, routes: dict[str, object]) -> None:
        self.routes = routes
        self.calls: dict[str, int] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.calls[url] = self.calls.get(url, 0) + 1
        route = self.routes[url]
        if isinstance(route, Exception):
            raise route
        assert isinstance(route, httpx.Response)
        return route


def _use_case(*, raw_dir: Path, db_path: Path, router: Router) -> IngestUseCase:
    client = httpx.Client(transport=httpx.MockTransport(router))
    source = FootballDataSource(
        base_url=BASE,
        raw_dir=raw_dir,
        max_retries=2,
        backoff_base_seconds=0.01,
        client=client,
        sleep=lambda _: None,
    )
    repository = SqliteMatchRepository(db_path)
    repository.migrate()
    parser = FootballDataCsvParser(primary_bookmaker="B365", average_bookmaker="Avg")
    return IngestUseCase(
        source=source,
        parser=parser,
        repository=repository,
        clock=FixedClock(),
        leagues=(E0, SP1),
        seasons=(SEASON,),
    )


def test_ingest_failure_then_resume_uses_cache_and_upserts(tmp_path: Path) -> None:
    e0_bytes = (FIXTURES / "E0_2324_sample.csv").read_bytes()
    leg_bytes = (FIXTURES / "E0_9900_legacy.csv").read_bytes()
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "match_engine.db"
    router = Router(
        {
            E0_URL: httpx.Response(200, content=e0_bytes),
            SP1_URL: httpx.Response(503),
        }
    )

    # --- Run 1: E0 succeeds, SP1 fails after exhausting retries -------------
    first = _use_case(raw_dir=raw_dir, db_path=db_path, router=router).run()

    assert [(o.league_code, o.status) for o in first.outcomes] == [
        ("E0", OutcomeStatus.INGESTED),
        ("SP1", OutcomeStatus.FAILED),
    ]
    e0_outcome = first.outcomes[0]
    assert e0_outcome.row_count == 4
    assert e0_outcome.missing_odds_rows == 1
    assert "2 unplayable rows skipped" in e0_outcome.message
    assert "1 duplicate rows collapsed" in e0_outcome.message
    assert first.has_failures
    assert router.calls == {E0_URL: 1, SP1_URL: 2}
    assert (raw_dir / "E0" / "2324.csv").read_bytes() == e0_bytes
    assert not (raw_dir / "SP1" / "2324.csv").exists()
    assert not list(raw_dir.rglob("*.part"))

    repository = SqliteMatchRepository(db_path)
    assert repository.match_counts() == (
        MatchCount(league_code="E0", season="2023/24", matches=4, missing_odds=1),
    )
    assert [record.status for record in repository.recent_ingests()] == [
        IngestStatus.FAILED,
        IngestStatus.COMPLETED,
    ]

    # --- Run 2: E0 skipped from cache/log; SP1 now succeeds ----------------
    router.routes[SP1_URL] = httpx.Response(200, content=leg_bytes)
    second = _use_case(raw_dir=raw_dir, db_path=db_path, router=router).run()

    assert [(o.league_code, o.status) for o in second.outcomes] == [
        ("E0", OutcomeStatus.SKIPPED),
        ("SP1", OutcomeStatus.INGESTED),
    ]
    # E0 was answered from the raw cache: still only one HTTP request ever.
    assert router.calls == {E0_URL: 1, SP1_URL: 3}
    assert repository.match_counts() == (
        MatchCount(league_code="E0", season="2023/24", matches=4, missing_odds=1),
        MatchCount(league_code="SP1", season="2023/24", matches=1, missing_odds=0),
    )
    assert [record.status for record in repository.recent_ingests(limit=10)] == [
        IngestStatus.COMPLETED,  # SP1 run 2
        IngestStatus.FAILED,  # SP1 run 1
        IngestStatus.COMPLETED,  # E0 run 1
    ]

    # --- Run 3: nothing to do, nothing fetched, nothing written ------------
    third = _use_case(raw_dir=raw_dir, db_path=db_path, router=router).run()

    assert {o.status for o in third.outcomes} == {OutcomeStatus.SKIPPED}
    assert router.calls == {E0_URL: 1, SP1_URL: 3}
    assert len(repository.recent_ingests(limit=10)) == 3

    # --- Recovery: DB lost, raw cache intact -> rebuild offline ------------
    db_path.unlink()
    rebuilt = _use_case(raw_dir=raw_dir, db_path=db_path, router=router).run()

    assert {o.status for o in rebuilt.outcomes} == {OutcomeStatus.INGESTED}
    assert router.calls == {E0_URL: 1, SP1_URL: 3}  # zero new HTTP requests
    rebuilt_repo = SqliteMatchRepository(db_path)
    assert sum(count.matches for count in rebuilt_repo.match_counts()) == 5
    stored_dates = rebuilt_repo.match_counts()
    assert {(c.league_code, c.season) for c in stored_dates} == {
        ("E0", "2023/24"),
        ("SP1", "2023/24"),
    }
