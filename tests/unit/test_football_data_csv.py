"""Parser adapter tests against committed fixture files (no network)."""

from datetime import date
from pathlib import Path

import pytest

from match_engine.adapters.ingest.football_data_csv import FootballDataCsvParser
from match_engine.application.errors import ParseError

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "football_data"


def _parser() -> FootballDataCsvParser:
    return FootballDataCsvParser(primary_bookmaker="B365", average_bookmaker="Avg")


def test_parses_modern_season_file_and_counts_anomalies() -> None:
    content = (FIXTURES / "E0_2324_sample.csv").read_bytes()

    result = _parser().parse(content, league_code="E0", season="2023/24")

    assert len(result.matches) == 4
    assert result.skipped_rows == 2  # postponed row without score + invalid date
    assert result.duplicate_rows == 1  # repeated Arsenal fixture collapsed

    by_home = {match.home_team: match for match in result.matches}
    burnley = by_home["Burnley"]
    assert burnley.match_date == date(2023, 8, 11)
    assert (burnley.home_goals, burnley.away_goals) == (0, 3)
    assert (burnley.odds.home, burnley.odds.draw, burnley.odds.away) == (9.5, 5.5, 1.36)
    assert burnley.odds_source == "B365"
    assert burnley.average_odds is not None
    assert burnley.average_odds.home == 9.0
    assert (burnley.shots_home, burnley.shots_away) == (6, 19)
    assert (burnley.shots_on_target_home, burnley.shots_on_target_away) == (2, 9)
    assert burnley.league_code == "E0"
    assert burnley.season == "2023/24"


def test_row_missing_primary_odds_is_kept_with_partial_odds() -> None:
    content = (FIXTURES / "E0_2324_sample.csv").read_bytes()

    result = _parser().parse(content, league_code="E0", season="2023/24")

    by_home = {match.home_team: match for match in result.matches}
    sheffield = by_home["Sheffield United"]
    assert not sheffield.odds.is_complete
    assert sheffield.odds.home is None
    assert sheffield.average_odds is not None
    assert sheffield.average_odds.home == 3.60


def test_legacy_file_with_two_digit_year_and_fewer_columns() -> None:
    content = (FIXTURES / "E0_9900_legacy.csv").read_bytes()

    result = _parser().parse(content, league_code="E0", season="1999/00")

    assert len(result.matches) == 1
    match = result.matches[0]
    assert match.match_date == date(1999, 8, 14)
    assert match.home_team == "Coventry"
    assert match.away_team == "Southampton"
    assert match.odds.is_complete
    assert match.average_odds is None
    assert match.shots_home is None


def test_utf8_bom_and_messy_whitespace_are_tolerated() -> None:
    content = (
        "\ufeffDate,HomeTeam,AwayTeam,FTHG,FTAG,B365H,B365D,B365A\n"
        "14/08/99,  Coventry  , Southampton ,0,1,2.20,3.30,3.20\n"
    ).encode("utf-8")

    result = _parser().parse(content, league_code="E0", season="1999/00")

    assert len(result.matches) == 1
    assert result.matches[0].home_team == "Coventry"


def test_invalid_prices_become_missing_odds_not_failures() -> None:
    content = (
        b"Date,HomeTeam,AwayTeam,FTHG,FTAG,B365H,B365D,B365A\n"
        b"14/08/99,Coventry,Southampton,0,1,1.00,abc,3.20\n"
    )

    result = _parser().parse(content, league_code="E0", season="1999/00")

    assert len(result.matches) == 1
    odds = result.matches[0].odds
    assert (odds.home, odds.draw, odds.away) == (None, None, 3.20)


def test_file_without_required_columns_is_rejected() -> None:
    content = b"Date,HomeTeam,AwayTeam,FTHG\n14/08/99,Coventry,Southampton,0\n"

    with pytest.raises(ParseError, match="FTAG"):
        _parser().parse(content, league_code="E0", season="1999/00")


def test_empty_file_is_rejected() -> None:
    with pytest.raises(ParseError):
        _parser().parse(b"", league_code="E0", season="1999/00")


def test_header_only_file_yields_no_matches() -> None:
    content = b"Date,HomeTeam,AwayTeam,FTHG,FTAG,B365H,B365D,B365A\n"

    result = _parser().parse(content, league_code="E0", season="1999/00")

    assert result.matches == ()
    assert result.skipped_rows == 0
