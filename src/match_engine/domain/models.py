"""Core domain value objects.

Pure data + invariants: no I/O, no third-party imports, no framework types.
"""

import hashlib
import math
from dataclasses import dataclass
from datetime import date

from match_engine.domain.errors import DomainError, InvalidMatchError, InvalidOddsError


@dataclass(frozen=True, slots=True)
class League:
    """A competition we ingest (e.g. E0 = English Premier League)."""

    code: str
    name: str
    country: str

    def __post_init__(self) -> None:
        if not self.code.strip():
            raise DomainError("league code must not be empty")
        if not self.name.strip():
            raise DomainError("league name must not be empty")


@dataclass(frozen=True, slots=True)
class Season:
    """A season: human label (``2024/25``) and source code (``2425``)."""

    label: str
    code: str

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise DomainError("season label must not be empty")
        if not self.code.strip():
            raise DomainError("season code must not be empty")


@dataclass(frozen=True, slots=True)
class Odds:
    """Decimal bookmaker odds for the three outcomes. ``None`` means missing."""

    home: float | None
    draw: float | None
    away: float | None

    def __post_init__(self) -> None:
        for name, value in (("home", self.home), ("draw", self.draw), ("away", self.away)):
            if value is None:
                continue
            if not math.isfinite(value) or value <= 1.0:
                raise InvalidOddsError(
                    f"{name} odds must be a finite decimal greater than 1.0, got {value!r}"
                )

    @property
    def is_complete(self) -> bool:
        """True when all three outcome prices are present."""
        return self.home is not None and self.draw is not None and self.away is not None


@dataclass(frozen=True, slots=True)
class Match:
    """A played match with its result and pre-match bookmaker odds."""

    match_id: str
    league_code: str
    season: str
    match_date: date
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    odds: Odds
    odds_source: str
    average_odds: Odds | None = None
    shots_home: int | None = None
    shots_away: int | None = None
    shots_on_target_home: int | None = None
    shots_on_target_away: int | None = None

    def __post_init__(self) -> None:
        if not self.league_code.strip() or not self.season.strip():
            raise InvalidMatchError("league code and season must not be empty")
        if not self.home_team.strip() or not self.away_team.strip():
            raise InvalidMatchError("team names must not be empty")
        if self.home_team == self.away_team:
            raise InvalidMatchError("home and away teams must differ")
        if self.home_goals < 0 or self.away_goals < 0:
            raise InvalidMatchError("goals must be non-negative")
        if not self.odds_source.strip():
            raise InvalidMatchError("odds source must not be empty")
        if not self.match_id.strip():
            raise InvalidMatchError("match_id must not be empty")


def make_match_id(
    league_code: str,
    season: str,
    match_date: date,
    home_team: str,
    away_team: str,
) -> str:
    """Deterministic identifier so re-ingesting the same fixture upserts it.

    The key is the natural identity of a fixture within a season: competition,
    season, date, and both teams. The hash keeps the stored key compact.
    """
    natural_key = "|".join((league_code, season, match_date.isoformat(), home_team, away_team))
    # SHA-1 is used as a fixture identity key, not for security.
    return hashlib.sha1(natural_key.encode("utf-8")).hexdigest()
