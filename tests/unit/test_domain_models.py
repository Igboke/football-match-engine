"""Domain value objects and invariants."""

from datetime import date

import pytest

from match_engine.domain.errors import DomainError, InvalidMatchError, InvalidOddsError
from match_engine.domain.models import League, Match, Odds, Season, make_match_id


def _match(**overrides: object) -> Match:
    fields: dict[str, object] = {
        "match_id": "id-1",
        "league_code": "E0",
        "season": "2023/24",
        "match_date": date(2023, 8, 11),
        "home_team": "Burnley",
        "away_team": "Man City",
        "home_goals": 0,
        "away_goals": 3,
        "odds": Odds(home=9.5, draw=5.5, away=1.36),
        "odds_source": "B365",
    }
    fields.update(overrides)
    return Match(**fields)  # type: ignore[arg-type]


def test_match_id_is_deterministic_and_sensitive_to_every_component() -> None:
    base = make_match_id("E0", "2023/24", date(2023, 8, 11), "Burnley", "Man City")
    assert base == make_match_id("E0", "2023/24", date(2023, 8, 11), "Burnley", "Man City")
    assert base != make_match_id("E0", "2024/25", date(2023, 8, 11), "Burnley", "Man City")
    assert base != make_match_id("SP1", "2023/24", date(2023, 8, 11), "Burnley", "Man City")
    assert base != make_match_id("E0", "2023/24", date(2023, 8, 12), "Burnley", "Man City")
    assert base != make_match_id("E0", "2023/24", date(2023, 8, 11), "Man City", "Burnley")
    assert len(base) == 40


def test_odds_accept_missing_and_reject_invalid_prices() -> None:
    partial = Odds(home=2.0, draw=None, away=None)
    assert not partial.is_complete
    assert Odds(home=2.0, draw=3.0, away=4.0).is_complete

    for bad in (0.0, 1.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(InvalidOddsError):
            Odds(home=bad, draw=3.0, away=4.0)


def test_match_rejects_invalid_values() -> None:
    with pytest.raises(InvalidMatchError):
        _match(home_goals=-1)
    with pytest.raises(InvalidMatchError):
        _match(away_goals=-2)
    with pytest.raises(InvalidMatchError):
        _match(home_team="Burnley", away_team="Burnley")
    with pytest.raises(InvalidMatchError):
        _match(home_team="  ")
    with pytest.raises(InvalidMatchError):
        _match(odds_source=" ")


def test_league_and_season_require_names() -> None:
    with pytest.raises(DomainError):
        League(code=" ", name="Premier League", country="England")
    with pytest.raises(DomainError):
        Season(label="2023/24", code=" ")
