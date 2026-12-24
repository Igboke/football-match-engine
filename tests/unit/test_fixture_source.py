"""File-backed fixture source parser tests (CSV and JSON, offline)."""

from datetime import date
from pathlib import Path

import pytest

from match_engine.adapters.fixtures.file_source import FileFixtureSource
from match_engine.application.errors import FixtureInputError
from match_engine.domain.models import Fixture


def _fixture(
    day: str = "2026-12-26",
    league: str = "E0",
    home: str = "Arsenal",
    away: str = "Chelsea",
) -> Fixture:
    return Fixture(
        fixture_date=date.fromisoformat(day),
        league_code=league,
        home_team=home,
        away_team=away,
    )


def test_loads_csv_with_trimming_extra_columns_and_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "fixtures.csv"
    path.write_text(
        "date,league,home_team,away_team,note\n"
        " 2026-12-26 , E0 , Arsenal , Chelsea ,opener\n"
        "2026-12-27,E0,Arsenal,Chelsea,duplicate\n",
        encoding="utf-8",
    )

    fixtures = FileFixtureSource(path).load()

    assert fixtures == (
        _fixture(),
        _fixture(day="2026-12-27"),
    )


def test_loads_json_with_extra_keys_and_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "fixtures.JSON"
    path.write_text(
        '[{"date":"2026-12-26","league":"SP1","home_team":"Real Madrid",'
        '"away_team":"Sevilla","note":"keep ignored"},'
        '{"date":"2026-12-27","league":"E0","home_team":"Liverpool",'
        '"away_team":"Everton"}]',
        encoding="utf-8",
    )

    fixtures = FileFixtureSource(path).load()

    assert fixtures == (
        _fixture(league="SP1", home="Real Madrid", away="Sevilla"),
        _fixture(day="2026-12-27", home="Liverpool", away="Everton"),
    )


def test_accepts_uppercase_csv_suffix_and_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "fixtures.CSV"
    path.write_text(
        "\ufeffdate,league,home_team,away_team\n2026-12-26,E0,Arsenal,Chelsea\n",
        encoding="utf-8",
    )

    assert FileFixtureSource(path).load() == (_fixture(),)


def test_missing_file_and_unsupported_suffix_raise_fixture_input_error(tmp_path: Path) -> None:
    with pytest.raises(FixtureInputError, match="cannot read fixture CSV file"):
        FileFixtureSource(tmp_path / "missing.csv").load()

    path = tmp_path / "fixtures.txt"
    path.write_text("date,league,home_team,away_team\n", encoding="utf-8")
    with pytest.raises(FixtureInputError, match="unsupported fixture file type"):
        FileFixtureSource(path).load()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "empty or has no header"),
        ("date,league,home_team,away_team\n", "contains no fixtures"),
        ("date,league,home\n2026-12-26,E0,Arsenal\n", "missing required column"),
        ("date,league,home,away\n2026-12-26,E0,Arsenal,Chelsea\n", "missing required column"),
        (
            "date,league,home_team,away_team\n2026-12-26,E0,,Chelsea\n",
            "row 2: missing required field",
        ),
        (
            "date,league,home_team,away_team\n2026-02-30,E0,Arsenal,Chelsea\n",
            "row 2: invalid date '2026-02-30'",
        ),
        (
            "date,league,home_team,away_team\n20261226,E0,Arsenal,Chelsea\n",
            "row 2: invalid date '20261226'",
        ),
        (
            "date,league,home_team,away_team\n2026-12-26,E0,Arsenal,Arsenal\n",
            "row 2: home and away teams must differ",
        ),
    ],
)
def test_invalid_csv_has_row_context(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(FixtureInputError, match=message):
        FileFixtureSource(path).load()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[]", "contains no fixtures"),
        ('{"date":"2026-12-26"}', "top-level array of objects"),
        ('[{"date":', "invalid JSON"),
        ('["not-an-object"]', "item 1: expected an object"),
        (
            '[{"date":"2026-12-26","league":"E0","home_team":"Arsenal"}]',
            "item 1: missing required field\\(s\\): away_team",
        ),
        (
            '[{"date":"2026-12-26","league":"E0","home_team":7,"away_team":"Chelsea"}]',
            "item 1: field 'home_team' must be a string",
        ),
        (
            '[{"date":"2026-12-26","league":"E0","home":"Arsenal","away":"Chelsea"}]',
            "item 1: missing required field",
        ),
        (
            '[{"date":20261226,"league":"E0","home_team":"Arsenal","away_team":"Chelsea"}]',
            "item 1: field 'date' must be a string",
        ),
    ],
)
def test_invalid_json_has_item_context(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(FixtureInputError, match=message):
        FileFixtureSource(path).load()
