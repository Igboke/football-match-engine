"""Ingest use case tests with in-memory fakes (no filesystem, no network)."""

import hashlib
from datetime import UTC, date, datetime

import pytest

from match_engine.application.dtos import (
    IngestRecord,
    IngestStatus,
    MatchCount,
    RawDownload,
    SeasonParseResult,
)
from match_engine.application.errors import ParseError, SelectionError, SourceError
from match_engine.application.use_cases.ingest import IngestUseCase, OutcomeStatus
from match_engine.domain.models import League, Match, Odds, Season, make_match_id

E0 = League(code="E0", name="English Premier League", country="England")
SP1 = League(code="SP1", name="Spanish La Liga", country="Spain")
S2324 = Season(label="2023/24", code="2324")
S2425 = Season(label="2024/25", code="2425")
NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


class FixedClock:
    def now(self) -> datetime:
        return NOW


def _match(
    home: str = "Arsenal",
    away: str = "Chelsea",
    *,
    complete_odds: bool = True,
    match_date: date = date(2023, 8, 12),
    league_code: str = "E0",
    season: str = "2023/24",
) -> Match:
    odds = Odds(2.0, 3.4, 4.1) if complete_odds else Odds(None, 3.4, 4.1)
    return Match(
        match_id=make_match_id(league_code, season, match_date, home, away),
        league_code=league_code,
        season=season,
        match_date=match_date,
        home_team=home,
        away_team=away,
        home_goals=2,
        away_goals=1,
        odds=odds,
        odds_source="B365",
    )


class FakeSource:
    def __init__(self, payloads: dict[tuple[str, str], bytes | Exception]) -> None:
        self.payloads = payloads
        self.calls: list[tuple[str, str, bool]] = []

    def url_for(self, league: League, season: Season) -> str:
        return f"https://example.test/{season.code}/{league.code}.csv"

    def fetch(self, league: League, season: Season, *, force: bool = False) -> RawDownload:
        self.calls.append((league.code, season.label, force))
        payload = self.payloads[(league.code, season.label)]
        if isinstance(payload, Exception):
            raise payload
        return RawDownload(
            url=self.url_for(league, season),
            content=payload,
            raw_path=f"/cache/{league.code}/{season.code}.csv",
            from_cache=False,
        )


class FakeParser:
    def __init__(self, results: dict[bytes, SeasonParseResult | Exception]) -> None:
        self.results = results
        self.calls: list[tuple[bytes, str, str]] = []

    def parse(self, content: bytes, *, league_code: str, season: str) -> SeasonParseResult:
        self.calls.append((content, league_code, season))
        result = self.results[content]
        if isinstance(result, Exception):
            raise result
        return result


class InMemoryMatchRepository:
    def __init__(self) -> None:
        self.records: list[IngestRecord] = []
        self.saved: list[tuple[League, Season, tuple[Match, ...], IngestRecord]] = []
        self.matches: dict[str, Match] = {}

    def migrate(self) -> None:
        pass

    def schema_version(self) -> int:
        return 1

    def get_completed_ingest(
        self, league_code: str, season: str, source_url: str, file_sha256: str
    ) -> IngestRecord | None:
        for record in reversed(self.records):
            if (
                record.status is IngestStatus.COMPLETED
                and record.league_code == league_code
                and record.season == season
                and record.source_url == source_url
                and record.file_sha256 == file_sha256
            ):
                return record
        return None

    def record_ingest(self, record: IngestRecord) -> None:
        self.records.append(record)

    def save_season(
        self,
        league: League,
        season: Season,
        matches: tuple[Match, ...],
        record: IngestRecord,
    ) -> None:
        self.saved.append((league, season, tuple(matches), record))
        self.records.append(record)
        for match in matches:
            self.matches[match.match_id] = match

    def match_counts(self) -> tuple[MatchCount, ...]:
        return ()

    def recent_ingests(self, limit: int = 20) -> tuple[IngestRecord, ...]:
        return tuple(reversed(self.records))[:limit]


def _standard_setup() -> tuple[
    IngestUseCase, FakeSource, FakeParser, InMemoryMatchRepository, dict[bytes, bytes]
]:
    payloads: dict[tuple[str, str], bytes] = {}
    parse_results: dict[bytes, SeasonParseResult | Exception] = {}
    content_by_key: dict[bytes, bytes] = {}
    for league in (E0, SP1):
        for season in (S2324, S2425):
            payload = f"{league.code}-{season.code}".encode()
            payloads[(league.code, season.label)] = payload
            content_by_key[(league.code, season.label)] = payload
            match = _match(
                home=f"{league.code} Home {season.code}",
                away=f"{league.code} Away {season.code}",
                league_code=league.code,
                season=season.label,
            )
            parse_results[payload] = SeasonParseResult(matches=(match,))
    source = FakeSource(payloads)
    parser = FakeParser(parse_results)
    repository = InMemoryMatchRepository()
    use_case = IngestUseCase(
        source=source,
        parser=parser,
        repository=repository,
        clock=FixedClock(),
        leagues=(E0, SP1),
        seasons=(S2324, S2425),
    )
    return use_case, source, parser, repository, content_by_key


def test_ingests_every_league_season_combination_in_order() -> None:
    use_case, source, parser, repository, content_by_key = _standard_setup()

    report = use_case.run()

    assert [(o.league_code, o.season) for o in report.outcomes] == [
        ("E0", "2023/24"),
        ("E0", "2024/25"),
        ("SP1", "2023/24"),
        ("SP1", "2024/25"),
    ]
    assert report.count(OutcomeStatus.INGESTED) == 4
    assert report.count(OutcomeStatus.SKIPPED) == 0
    assert report.count(OutcomeStatus.FAILED) == 0
    assert report.ingested_rows == 4
    assert not report.has_failures
    assert len(repository.saved) == 4
    assert len(repository.matches) == 4
    assert len(source.calls) == 4
    assert len(parser.calls) == 4

    first_record = repository.saved[0][3]
    payload = content_by_key[("E0", "2023/24")]
    assert first_record.status is IngestStatus.COMPLETED
    assert first_record.row_count == 1
    assert first_record.file_sha256 == hashlib.sha256(payload).hexdigest()
    assert first_record.byte_size == len(payload)
    assert first_record.fetched_at == NOW
    assert first_record.source_url == "https://example.test/2324/E0.csv"
    assert first_record.missing_odds_rows == 0
    assert first_record.error is None


def test_second_run_skips_completed_seasons_without_rewriting() -> None:
    use_case, source, parser, repository, _ = _standard_setup()
    use_case.run()
    saved_before = len(repository.saved)
    parsed_before = len(parser.calls)

    report = use_case.run()

    assert report.count(OutcomeStatus.SKIPPED) == 4
    assert report.count(OutcomeStatus.INGESTED) == 0
    assert all(outcome.row_count == 1 for outcome in report.outcomes)
    assert len(repository.saved) == saved_before
    assert len(parser.calls) == parsed_before  # skipped before parsing
    assert len(source.calls) == 8  # fetch is still attempted (cache in real adapter)
    assert len(repository.records) == 4  # no new ingest-log rows for skips


def test_changed_file_hash_triggers_reingest() -> None:
    source = FakeSource({("E0", "2023/24"): b"v1"})
    parser = FakeParser(
        {
            b"v1": SeasonParseResult(matches=(_match(),)),
            b"v2": SeasonParseResult(matches=(_match(home="Liverpool"),)),
        }
    )
    repository = InMemoryMatchRepository()
    use_case = IngestUseCase(
        source=source,
        parser=parser,
        repository=repository,
        clock=FixedClock(),
        leagues=(E0,),
        seasons=(S2324,),
    )
    use_case.run()
    source.payloads[("E0", "2023/24")] = b"v2"

    report = use_case.run()

    assert report.count(OutcomeStatus.INGESTED) == 1
    assert len(repository.saved) == 2
    assert repository.saved[-1][3].file_sha256 == hashlib.sha256(b"v2").hexdigest()
    assert len(repository.matches) == 2


def test_fetch_failure_is_recorded_and_other_seasons_continue() -> None:
    use_case, source, _, repository, _ = _standard_setup()
    source.payloads[("SP1", "2023/24")] = SourceError("HTTP 503 for SP1 (not retryable)")

    report = use_case.run()

    assert report.count(OutcomeStatus.INGESTED) == 3
    assert report.count(OutcomeStatus.FAILED) == 1
    assert report.has_failures
    failed = next(o for o in report.outcomes if o.status is OutcomeStatus.FAILED)
    assert (failed.league_code, failed.season) == ("SP1", "2023/24")
    assert "HTTP 503" in failed.message

    failed_record = next(
        record for record in repository.records if record.status is IngestStatus.FAILED
    )
    assert failed_record.status is IngestStatus.FAILED
    assert failed_record.file_sha256 is None
    assert failed_record.byte_size == 0
    assert failed_record.row_count == 0
    assert failed_record.error == "HTTP 503 for SP1 (not retryable)"
    assert (
        repository.get_completed_ingest("SP1", "2023/24", "https://example.test/2324/SP1.csv", "")
        is None
    )


def test_parse_failure_is_recorded_as_failed_with_file_hash() -> None:
    use_case, source, parser, repository, _ = _standard_setup()
    bad_payload = b"broken,file"
    source.payloads[("E0", "2024/25")] = bad_payload
    parser.results[bad_payload] = ParseError("missing required column(s): FTAG")

    report = use_case.run()

    assert report.count(OutcomeStatus.INGESTED) == 3
    failed = next(o for o in report.outcomes if o.status is OutcomeStatus.FAILED)
    assert failed.season == "2024/25"
    assert "FTAG" in failed.message
    assert len(repository.saved) == 3
    failed_record = next(
        record for record in repository.records if record.status is IngestStatus.FAILED
    )
    assert failed_record.status is IngestStatus.FAILED
    assert failed_record.file_sha256 == hashlib.sha256(bad_payload).hexdigest()
    assert failed_record.byte_size == len(bad_payload)
    assert failed_record.error is not None and "FTAG" in failed_record.error


def test_force_bypasses_completed_record_and_propagates_to_source() -> None:
    use_case, source, parser, repository, _ = _standard_setup()
    use_case.run()
    parsed_before = len(parser.calls)

    report = use_case.run(force=True)

    assert report.count(OutcomeStatus.INGESTED) == 4
    assert len(repository.saved) == 8
    assert len(parser.calls) == parsed_before + 4
    assert all(call[2] is True for call in source.calls[-4:])


def test_filters_by_league_and_by_season_label_or_code() -> None:
    use_case, _, _, _, _ = _standard_setup()

    only_e0 = use_case.run(league_codes=["E0"])
    assert [(o.league_code, o.season) for o in only_e0.outcomes] == [
        ("E0", "2023/24"),
        ("E0", "2024/25"),
    ]

    only_2425_by_label = use_case.run(season_codes=["2024/25"])
    assert {o.season for o in only_2425_by_label.outcomes} == {"2024/25"}
    assert len(only_2425_by_label.outcomes) == 2

    only_2324_by_code = use_case.run(season_codes=["2324"])
    assert {o.season for o in only_2324_by_code.outcomes} == {"2023/24"}

    both = use_case.run(league_codes=["SP1"], season_codes=["2425"])
    assert [(o.league_code, o.season, o.status) for o in both.outcomes] == [
        ("SP1", "2024/25", OutcomeStatus.SKIPPED)
    ]

    everything = use_case.run(league_codes=[], season_codes=[])
    assert len(everything.outcomes) == 4


def test_unknown_selection_is_rejected_before_any_fetch() -> None:
    use_case, source, _, _, _ = _standard_setup()

    with pytest.raises(SelectionError, match="unknown league code: XX"):
        use_case.run(league_codes=["XX"])
    with pytest.raises(SelectionError, match="unknown season: 1999/00"):
        use_case.run(season_codes=["1999/00"])
    assert source.calls == []


def test_missing_odds_rows_are_counted_in_outcome_and_record() -> None:
    payload = b"payload"
    parser = FakeParser(
        {
            payload: SeasonParseResult(
                matches=(_match(), _match(home="Liverpool", complete_odds=False))
            )
        }
    )
    repository = InMemoryMatchRepository()
    use_case = IngestUseCase(
        source=FakeSource({("E0", "2023/24"): payload}),
        parser=parser,
        repository=repository,
        clock=FixedClock(),
        leagues=(E0,),
        seasons=(S2324,),
    )

    report = use_case.run()

    outcome = report.outcomes[0]
    assert outcome.row_count == 2
    assert outcome.missing_odds_rows == 1
    assert repository.saved[0][3].missing_odds_rows == 1
