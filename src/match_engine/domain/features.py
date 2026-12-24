"""Pure, leak-free pre-match feature builder (decision D-004).

Every feature for a fixture uses only information knowable before kickoff:

- Elo ratings: home/away ``rating_before`` snapshots from the Phase 2 replay.
- Rolling form / shots form: matches with ``match_date`` **strictly before**
  the fixture date (same-day matches are excluded and update state only after
  all fixtures of that day have been featurized).
- Rest days: days since the team's previous match strictly before the fixture
  date, capped at ``rest_cap_days``; ``default_rest_days`` for a first match.

Rows are returned in the deterministic replay order
``(match_date, league_code, match_id)``.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from match_engine.domain.elo import EloSnapshot, Side
from match_engine.domain.errors import (
    InvalidFeatureConfigError,
    MissingEloSnapshotError,
    UnknownFeatureError,
)
from match_engine.domain.models import Match, Outcome

ELO_FEATURES: tuple[str, ...] = ("elo_diff", "home_advantage")
FORM_FEATURES: tuple[str, ...] = (
    "home_form_gf5",
    "home_form_ga5",
    "away_form_gf5",
    "away_form_ga5",
)
REST_FEATURES: tuple[str, ...] = ("home_rest_days", "away_rest_days")
SHOTS_FEATURES: tuple[str, ...] = (
    "home_sot_form_for5",
    "home_sot_form_against5",
    "away_sot_form_for5",
    "away_sot_form_against5",
)
BASELINE_FEATURE_NAMES: tuple[str, ...] = ELO_FEATURES + FORM_FEATURES + REST_FEATURES
FEATURE_NAMES: tuple[str, ...] = BASELINE_FEATURE_NAMES + SHOTS_FEATURES
_FEATURE_INDEX: dict[str, int] = {name: index for index, name in enumerate(FEATURE_NAMES)}


@dataclass(frozen=True, slots=True)
class _TeamMatch:
    goals_for: int
    goals_against: int
    shots_for: int | None
    shots_against: int | None


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """Parameters of the as-of feature builder."""

    form_window: int = 5
    rest_cap_days: int = 14
    default_rest_days: float = 14.0

    def __post_init__(self) -> None:
        if self.form_window < 1:
            raise InvalidFeatureConfigError("form_window must be >= 1")
        if self.rest_cap_days < 1:
            raise InvalidFeatureConfigError("rest_cap_days must be >= 1")
        if not math.isfinite(self.default_rest_days):
            raise InvalidFeatureConfigError("default_rest_days must be finite")
        if not 0.0 <= self.default_rest_days <= float(self.rest_cap_days):
            raise InvalidFeatureConfigError("default_rest_days must be between 0 and rest_cap_days")


@dataclass(frozen=True, slots=True)
class FeatureRow:
    """One match's pre-match feature vector and known outcome."""

    match_id: str
    league_code: str
    season: str
    match_date: date
    features: tuple[float, ...]
    outcome: Outcome

    def feature(self, name: str) -> float:
        """Return one named feature from this row."""
        return self.features[feature_index(name)]


def feature_index(name: str) -> int:
    """Return the column index of a feature name in ``FEATURE_NAMES``."""
    try:
        return _FEATURE_INDEX[name]
    except KeyError as exc:
        raise UnknownFeatureError(f"unknown feature: {name}") from exc


def build_feature_rows(
    matches: Sequence[Match],
    snapshots: Sequence[EloSnapshot],
    config: FeatureConfig | None = None,
) -> tuple[FeatureRow, ...]:
    """Build leak-free feature rows for all matches, sorted chronologically.

    Raises ``MissingEloSnapshotError`` if a match lacks either side's Elo
    snapshot (the ratings must be recomputed with ``match-engine ratings``).
    """
    cfg = config if config is not None else FeatureConfig()
    ordered = sorted(
        matches, key=lambda match: (match.match_date, match.league_code, match.match_id)
    )
    snapshots_by_match: dict[str, dict[Side, EloSnapshot]] = {}
    for snapshot in snapshots:
        snapshots_by_match.setdefault(snapshot.match_id, {})[snapshot.side] = snapshot

    histories: dict[tuple[str, str], list[_TeamMatch]] = {}
    last_played: dict[tuple[str, str], date] = {}
    rows: list[FeatureRow] = []

    position = 0
    while position < len(ordered):
        day = ordered[position].match_date
        end = position
        while end < len(ordered) and ordered[end].match_date == day:
            end += 1

        for match in ordered[position:end]:
            match_snapshots = snapshots_by_match.get(match.match_id)
            if (
                match_snapshots is None
                or Side.HOME not in match_snapshots
                or Side.AWAY not in match_snapshots
            ):
                raise MissingEloSnapshotError(
                    f"missing Elo snapshots for match {match.match_id}; run 'match-engine ratings'"
                )
            home_snapshot = match_snapshots[Side.HOME]
            away_snapshot = match_snapshots[Side.AWAY]
            home_key = (match.league_code, match.home_team)
            away_key = (match.league_code, match.away_team)
            home_history = histories.get(home_key, [])
            away_history = histories.get(away_key, [])

            features = (
                home_snapshot.rating_before - away_snapshot.rating_before,
                1.0,
                _mean_goals_for(home_history),
                _mean_goals_against(home_history),
                _mean_goals_for(away_history),
                _mean_goals_against(away_history),
                _rest_days(last_played.get(home_key), day, cfg),
                _rest_days(last_played.get(away_key), day, cfg),
                _mean_shots_for(home_history),
                _mean_shots_against(home_history),
                _mean_shots_for(away_history),
                _mean_shots_against(away_history),
            )
            rows.append(
                FeatureRow(
                    match_id=match.match_id,
                    league_code=match.league_code,
                    season=match.season,
                    match_date=match.match_date,
                    features=features,
                    outcome=match.outcome,
                )
            )

        # Update state only after every fixture of the day is featurized.
        for match in ordered[position:end]:
            home_key = (match.league_code, match.home_team)
            away_key = (match.league_code, match.away_team)
            home_sot = match.shots_on_target_home
            away_sot = match.shots_on_target_away
            _append_history(
                histories.setdefault(home_key, []),
                _TeamMatch(
                    goals_for=match.home_goals,
                    goals_against=match.away_goals,
                    shots_for=home_sot,
                    shots_against=away_sot,
                ),
                cfg.form_window,
            )
            _append_history(
                histories.setdefault(away_key, []),
                _TeamMatch(
                    goals_for=match.away_goals,
                    goals_against=match.home_goals,
                    shots_for=away_sot,
                    shots_against=home_sot,
                ),
                cfg.form_window,
            )
            last_played[home_key] = day
            last_played[away_key] = day
        position = end

    return tuple(rows)


def _append_history(history: list[_TeamMatch], entry: _TeamMatch, window: int) -> None:
    history.append(entry)
    if len(history) > window:
        del history[0]


def _mean_goals_for(history: Sequence[_TeamMatch]) -> float:
    if not history:
        return 0.0
    return sum(entry.goals_for for entry in history) / len(history)


def _mean_goals_against(history: Sequence[_TeamMatch]) -> float:
    if not history:
        return 0.0
    return sum(entry.goals_against for entry in history) / len(history)


def _mean_shots_for(history: Sequence[_TeamMatch]) -> float:
    values = [entry.shots_for for entry in history if entry.shots_for is not None]
    if not values:
        return 0.0
    return sum(values) / len(values)


def _mean_shots_against(history: Sequence[_TeamMatch]) -> float:
    values = [entry.shots_against for entry in history if entry.shots_against is not None]
    if not values:
        return 0.0
    return sum(values) / len(values)


def _rest_days(previous: date | None, current: date, config: FeatureConfig) -> float:
    if previous is None:
        return float(config.default_rest_days)
    return float(min((current - previous).days, config.rest_cap_days))
