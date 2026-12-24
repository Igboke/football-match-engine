"""Elo rating engine: pure, chronological, no I/O.

Three-outcome football Elo (decision D-005):

- expected home score: ``E_h = 1 / (1 + 10^(-(R_h + H - R_a) / scale))``
- actual score: 1 home win, 0.5 draw, 0 away win
- update: ``delta = K * MOV * (S - E_h)``; home ``+delta``, away ``-delta``
- MOV (optional, FiveThirtyEight-style): scales K by goal difference and by how
  expected the win was; draws and disabled-MOV use 1.0
- between seasons of the same league, ratings regress toward the initial mean
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from match_engine.domain.errors import InvalidEloConfigError
from match_engine.domain.models import Match

_EXPONENT_LIMIT = 30.0
_MOV_DAMPENER_BASE = 2.2
_MOV_DAMPENER_SCALE = 0.001
_MOV_DAMPENER_FLOOR = 0.5


class Side(StrEnum):
    """Which side of a fixture a snapshot belongs to."""

    HOME = "home"
    AWAY = "away"


@dataclass(frozen=True, slots=True)
class EloConfig:
    """Parameters of the rating engine. Defaults are decision D-005."""

    initial_rating: float = 1500.0
    k_factor: float = 20.0
    home_advantage: float = 60.0
    season_regression: float = 0.25
    margin_of_victory: bool = True
    scale: float = 400.0

    def __post_init__(self) -> None:
        _require_finite("initial_rating", self.initial_rating)
        _require_finite("k_factor", self.k_factor)
        _require_finite("home_advantage", self.home_advantage)
        _require_finite("season_regression", self.season_regression)
        _require_finite("scale", self.scale)
        if self.k_factor < 0:
            raise InvalidEloConfigError("k_factor must be >= 0")
        if not 0.0 <= self.season_regression <= 1.0:
            raise InvalidEloConfigError("season_regression must be between 0 and 1")
        if self.scale <= 0:
            raise InvalidEloConfigError("scale must be > 0")


@dataclass(frozen=True, slots=True)
class RatingUpdate:
    """The result of rating one match."""

    home_rating: float
    away_rating: float
    home_change: float
    expected_home: float
    multiplier: float

    @property
    def away_change(self) -> float:
        """Away change is the exact negative of the home change (zero-sum)."""
        return -self.home_change


@dataclass(frozen=True, slots=True)
class EloSnapshot:
    """One team's rating before and after a single match."""

    match_id: str
    league_code: str
    season: str
    match_date: date
    team: str
    side: Side
    rating_before: float
    rating_after: float
    rating_change: float
    matches_played: int


@dataclass(frozen=True, slots=True)
class TeamRating:
    """A team's final rating within its league."""

    league_code: str
    team: str
    rating: float
    matches_played: int


@dataclass(frozen=True, slots=True)
class EloHistory:
    """Output of replaying a set of matches through the Elo engine."""

    snapshots: tuple[EloSnapshot, ...]
    final_ratings: tuple[TeamRating, ...]
    seasons_regressed: int

    @property
    def highest(self) -> EloSnapshot | None:
        """Snapshot with the highest post-match rating, if any."""
        if not self.snapshots:
            return None
        return max(self.snapshots, key=lambda snapshot: snapshot.rating_after)

    @property
    def lowest(self) -> EloSnapshot | None:
        """Snapshot with the lowest post-match rating, if any."""
        if not self.snapshots:
            return None
        return min(self.snapshots, key=lambda snapshot: snapshot.rating_after)


def expected_home_score(home_rating: float, away_rating: float, config: EloConfig) -> float:
    """Return the home side's expected score in [0, 1]."""
    exponent = (home_rating + config.home_advantage - away_rating) / config.scale
    clamped = max(-_EXPONENT_LIMIT, min(_EXPONENT_LIMIT, exponent))
    return 1.0 / (1.0 + 10.0 ** (-clamped))


def margin_of_victory_multiplier(
    home_goals: int,
    away_goals: int,
    home_rating: float,
    away_rating: float,
    config: EloConfig,
) -> float:
    """Return the K multiplier for the match's goal margin (1.0 for draws)."""
    if not config.margin_of_victory:
        return 1.0
    goal_diff = abs(home_goals - away_goals)
    if goal_diff == 0:
        return 1.0
    if home_goals > away_goals:
        winner_rating, loser_rating = home_rating, away_rating
    else:
        winner_rating, loser_rating = away_rating, home_rating
    dampener = max(
        _MOV_DAMPENER_FLOOR,
        _MOV_DAMPENER_BASE + (winner_rating - loser_rating) * _MOV_DAMPENER_SCALE,
    )
    return math.log1p(goal_diff) * _MOV_DAMPENER_BASE / dampener


def update_ratings(
    home_rating: float,
    away_rating: float,
    home_goals: int,
    away_goals: int,
    config: EloConfig,
) -> RatingUpdate:
    """Rate one played match; the two rating changes sum to zero."""
    expected_home = expected_home_score(home_rating, away_rating, config)
    if home_goals > away_goals:
        actual_home = 1.0
    elif home_goals < away_goals:
        actual_home = 0.0
    else:
        actual_home = 0.5
    multiplier = margin_of_victory_multiplier(
        home_goals, away_goals, home_rating, away_rating, config
    )
    home_change = config.k_factor * multiplier * (actual_home - expected_home)
    return RatingUpdate(
        home_rating=home_rating + home_change,
        away_rating=away_rating - home_change,
        home_change=home_change,
        expected_home=expected_home,
        multiplier=multiplier,
    )


def regress_toward_mean(rating: float, config: EloConfig) -> float:
    """Pull a rating toward the initial mean by the season-regression fraction."""
    return config.initial_rating + (1.0 - config.season_regression) * (
        rating - config.initial_rating
    )


def compute_elo_history(matches: Sequence[Match], config: EloConfig | None = None) -> EloHistory:
    """Replay matches chronologically and return snapshots plus final ratings.

    Ordering is ``(match_date, league_code, match_id)`` and is applied here, so
    callers cannot accidentally hand in a shuffled stream. No state from later
    matches can touch earlier snapshots: each match is rated once, in order.
    """
    cfg = config if config is not None else EloConfig()
    ordered = sorted(
        matches, key=lambda match: (match.match_date, match.league_code, match.match_id)
    )

    ratings: dict[tuple[str, str], float] = {}
    played: dict[tuple[str, str], int] = {}
    last_season: dict[str, str] = {}
    snapshots: list[EloSnapshot] = []
    seasons_regressed = 0

    for match in ordered:
        league = match.league_code
        previous_season = last_season.get(league)
        if previous_season is not None and previous_season != match.season:
            league_keys = [key for key in ratings if key[0] == league]
            for key in league_keys:
                ratings[key] = regress_toward_mean(ratings[key], cfg)
            seasons_regressed += 1
        last_season[league] = match.season

        home_key = (league, match.home_team)
        away_key = (league, match.away_team)
        home_before = ratings.get(home_key, cfg.initial_rating)
        away_before = ratings.get(away_key, cfg.initial_rating)

        update = update_ratings(home_before, away_before, match.home_goals, match.away_goals, cfg)
        played[home_key] = played.get(home_key, 0) + 1
        played[away_key] = played.get(away_key, 0) + 1
        ratings[home_key] = update.home_rating
        ratings[away_key] = update.away_rating

        snapshots.append(
            EloSnapshot(
                match_id=match.match_id,
                league_code=league,
                season=match.season,
                match_date=match.match_date,
                team=match.home_team,
                side=Side.HOME,
                rating_before=home_before,
                rating_after=update.home_rating,
                rating_change=update.home_change,
                matches_played=played[home_key],
            )
        )
        snapshots.append(
            EloSnapshot(
                match_id=match.match_id,
                league_code=league,
                season=match.season,
                match_date=match.match_date,
                team=match.away_team,
                side=Side.AWAY,
                rating_before=away_before,
                rating_after=update.away_rating,
                rating_change=update.away_change,
                matches_played=played[away_key],
            )
        )

    final_ratings = tuple(
        TeamRating(
            league_code=league,
            team=team,
            rating=rating,
            matches_played=played[(league, team)],
        )
        for (league, team), rating in sorted(ratings.items())
    )
    return EloHistory(
        snapshots=tuple(snapshots),
        final_ratings=final_ratings,
        seasons_regressed=seasons_regressed,
    )


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise InvalidEloConfigError(f"{name} must be finite, got {value!r}")
