"""Parser adapter for football-data.co.uk season CSV files.

Tolerates the differences that exist across seasons and divisions:

- ``dd/mm/yyyy`` and ``dd/mm/yy`` dates;
- UTF-8 (with or without BOM) or legacy single-byte encodings;
- optional columns that appear or disappear (shots, average odds, etc.).

Columns are located by header name. A file missing a truly required column
(``Date``, ``HomeTeam``, ``AwayTeam``, ``FTHG``, ``FTAG``) is rejected with
``ParseError``; individual rows that cannot form a valid match (postponed
games without a score, unparseable dates) are skipped and counted.
"""

import csv
import io
import math
from datetime import date, datetime

from match_engine.application.dtos import SeasonParseResult
from match_engine.application.errors import ParseError
from match_engine.domain.errors import DomainError
from match_engine.domain.models import Match, Odds, make_match_id

REQUIRED_COLUMNS = ("Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG")
DATE_FORMATS = ("%d/%m/%Y", "%d/%m/%y")


class FootballDataCsvParser:
    """Implements the ``SeasonFileParser`` port for football-data CSVs."""

    def __init__(self, *, primary_bookmaker: str, average_bookmaker: str) -> None:
        if not primary_bookmaker.strip() or not average_bookmaker.strip():
            raise ValueError("bookmaker column prefixes must not be empty")
        self._primary = primary_bookmaker.strip()
        self._average = average_bookmaker.strip()

    def parse(self, content: bytes, *, league_code: str, season: str) -> SeasonParseResult:
        text = _decode(content)
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            raise ParseError("file is empty or has no header row")
        headers = {str(name).strip() for name in reader.fieldnames if name is not None}
        missing = [column for column in REQUIRED_COLUMNS if column not in headers]
        if missing:
            raise ParseError(f"missing required column(s): {', '.join(missing)}")

        matches: dict[str, Match] = {}
        skipped_rows = 0
        duplicate_rows = 0
        for raw_row in reader:
            row: dict[str, str] = {}
            for key, value in raw_row.items():
                if key is None or value is None:
                    continue
                row[str(key).strip()] = str(value).strip()
            if not any(row.values()):
                continue
            match = self._parse_row(row, league_code=league_code, season=season)
            if match is None:
                skipped_rows += 1
                continue
            if match.match_id in matches:
                duplicate_rows += 1
            matches[match.match_id] = match

        return SeasonParseResult(
            matches=tuple(matches.values()),
            skipped_rows=skipped_rows,
            duplicate_rows=duplicate_rows,
        )

    def _parse_row(self, row: dict[str, str], *, league_code: str, season: str) -> Match | None:
        match_date = _parse_date(row.get("Date", ""))
        if match_date is None:
            return None
        home_team = _clean_team(row.get("HomeTeam", ""))
        away_team = _clean_team(row.get("AwayTeam", ""))
        if not home_team or not away_team:
            return None
        home_goals = _parse_int(row.get("FTHG", ""))
        away_goals = _parse_int(row.get("FTAG", ""))
        if home_goals is None or away_goals is None:
            return None

        primary_odds = self._parse_odds(row, self._primary)
        parsed_average = self._parse_odds(row, self._average)
        has_average = any(
            value is not None
            for value in (parsed_average.home, parsed_average.draw, parsed_average.away)
        )
        average_odds: Odds | None = parsed_average if has_average else None

        try:
            return Match(
                match_id=make_match_id(league_code, season, match_date, home_team, away_team),
                league_code=league_code,
                season=season,
                match_date=match_date,
                home_team=home_team,
                away_team=away_team,
                home_goals=home_goals,
                away_goals=away_goals,
                odds=primary_odds,
                odds_source=self._primary,
                average_odds=average_odds,
                shots_home=_parse_optional_int(row.get("HS", "")),
                shots_away=_parse_optional_int(row.get("AS", "")),
                shots_on_target_home=_parse_optional_int(row.get("HST", "")),
                shots_on_target_away=_parse_optional_int(row.get("AST", "")),
            )
        except DomainError:
            # Invariant violation (e.g. home team == away team): treat as unplayable row.
            return None

    def _parse_odds(self, row: dict[str, str], prefix: str) -> Odds:
        return Odds(
            home=_parse_price(row.get(f"{prefix}H", "")),
            draw=_parse_price(row.get(f"{prefix}D", "")),
            away=_parse_price(row.get(f"{prefix}A", "")),
        )


def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Older files may not be valid UTF-8; single-byte decoding never fails.
        return content.decode("latin-1")


def _clean_team(value: str) -> str:
    return " ".join(value.split())


def _parse_date(value: str) -> date | None:
    if not value:
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def _parse_int(value: str) -> int | None:
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _parse_optional_int(value: str) -> int | None:
    parsed = _parse_int(value)
    if parsed is None or parsed < 0:
        return None
    return parsed


def _parse_price(value: str) -> float | None:
    if not value:
        return None
    try:
        price = float(value)
    except ValueError:
        return None
    if not math.isfinite(price) or price <= 1.0:
        return None
    return price
