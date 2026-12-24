"""Walk-forward validation by season (decision D-004), pure and leak-free.

Seasons are ordered chronologically by their earliest fixture date (ties broken
by season label). For each evaluable season ``S_k`` (k >= 2), the training side
contains every match from seasons ``S_1 .. S_{k-1}`` and the test side contains
only matches from ``S_k``. The first season is warm-up only.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from match_engine.domain.features import FeatureRow


@dataclass(frozen=True, slots=True)
class SeasonFold:
    """One walk-forward fold: earlier seasons train, the next season tests."""

    index: int
    train_seasons: tuple[str, ...]
    test_season: str
    train_rows: tuple[FeatureRow, ...]
    test_rows: tuple[FeatureRow, ...]


def season_chronology(rows: Sequence[FeatureRow]) -> tuple[str, ...]:
    """Return season labels ordered by earliest fixture date, then label."""
    first_dates: dict[str, date] = {}
    for row in rows:
        current = first_dates.get(row.season)
        if current is None or row.match_date < current:
            first_dates[row.season] = row.match_date
    return tuple(sorted(first_dates, key=lambda season: (first_dates[season], season)))


def build_season_folds(rows: Sequence[FeatureRow]) -> tuple[SeasonFold, ...]:
    """Build deterministic season walk-forward folds from feature rows."""
    ordered = sorted(rows, key=lambda row: (row.match_date, row.league_code, row.match_id))
    seasons = season_chronology(ordered)
    folds: list[SeasonFold] = []
    for position in range(1, len(seasons)):
        test_season = seasons[position]
        train_seasons = seasons[:position]
        train_set = set(train_seasons)
        train_rows = tuple(row for row in ordered if row.season in train_set)
        test_rows = tuple(row for row in ordered if row.season == test_season)
        folds.append(
            SeasonFold(
                index=len(folds) + 1,
                train_seasons=train_seasons,
                test_season=test_season,
                train_rows=train_rows,
                test_rows=test_rows,
            )
        )
    return tuple(folds)
