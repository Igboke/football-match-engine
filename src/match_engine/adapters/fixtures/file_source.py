"""File-backed ``FixtureSource`` for user-supplied CSV or JSON fixture lists.

Canonical fields are ``date,league,home_team,away_team``. CSV files use a
header row (``csv.DictReader``) and JSON files are a top-level array of
objects. Extra columns/keys are ignored; every malformed row or item raises
``FixtureInputError`` with its row/item context.
"""

import csv
import json
import re
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

from match_engine.application.errors import FixtureInputError
from match_engine.domain.errors import DomainError
from match_engine.domain.models import Fixture

_REQUIRED_FIELDS: tuple[str, ...] = ("date", "league", "home_team", "away_team")
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ENCODING = "utf-8-sig"


class FileFixtureSource:
    """Load upcoming fixtures from a local ``.csv`` or ``.json`` file."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> tuple[Fixture, ...]:
        suffix = self._path.suffix.lower()
        if suffix == ".csv":
            rows = self._load_csv_rows()
        elif suffix == ".json":
            rows = self._load_json_rows()
        else:
            displayed = suffix if suffix else "(none)"
            raise FixtureInputError(
                f"unsupported fixture file type {displayed!r} for {self._path}; "
                "use a .csv or .json file"
            )
        if not rows:
            raise FixtureInputError(f"fixture file contains no fixtures: {self._path}")
        return tuple(_parse_row(values, context=context) for context, values in rows)

    def _load_csv_rows(self) -> list[tuple[str, Mapping[str, Any]]]:
        try:
            with self._path.open("r", encoding=_ENCODING, newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None:
                    raise FixtureInputError(f"fixture CSV is empty or has no header: {self._path}")
                header = [
                    name.strip() if isinstance(name, str) else "" for name in reader.fieldnames
                ]
                missing_columns = [name for name in _REQUIRED_FIELDS if name not in header]
                if missing_columns:
                    raise FixtureInputError(
                        f"fixture CSV header missing required column(s): "
                        f"{', '.join(missing_columns)}; expected "
                        f"{','.join(_REQUIRED_FIELDS)}"
                    )
                rows: list[tuple[str, Mapping[str, Any]]] = []
                for row_number, row in enumerate(reader, start=2):
                    normalized = {
                        (key.strip() if isinstance(key, str) else key): value
                        for key, value in row.items()
                    }
                    rows.append((f"row {row_number}", normalized))
                return rows
        except FixtureInputError:
            raise
        except (OSError, UnicodeError) as exc:
            raise FixtureInputError(f"cannot read fixture CSV file {self._path}: {exc}") from exc

    def _load_json_rows(self) -> list[tuple[str, Mapping[str, Any]]]:
        try:
            text = self._path.read_text(encoding=_ENCODING)
        except (OSError, UnicodeError) as exc:
            raise FixtureInputError(f"cannot read fixture JSON file {self._path}: {exc}") from exc
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise FixtureInputError(
                f"invalid JSON in fixture file {self._path}: {exc.msg} "
                f"at line {exc.lineno} column {exc.colno}"
            ) from exc
        if not isinstance(parsed, list):
            raise FixtureInputError(
                f"fixture JSON must be a top-level array of objects: {self._path}"
            )
        rows: list[tuple[str, Mapping[str, Any]]] = []
        for index, item in enumerate(parsed, start=1):
            context = f"item {index}"
            if not isinstance(item, dict):
                raise FixtureInputError(
                    f"{context}: expected an object with {','.join(_REQUIRED_FIELDS)}"
                )
            rows.append((context, item))
        return rows


def _parse_row(values: Mapping[str, Any], *, context: str) -> Fixture:
    missing = [
        name
        for name in _REQUIRED_FIELDS
        if name not in values
        or values[name] is None
        or (isinstance(values[name], str) and not values[name].strip())
    ]
    if missing:
        raise FixtureInputError(f"{context}: missing required field(s): {', '.join(missing)}")
    for name in _REQUIRED_FIELDS:
        if not isinstance(values[name], str):
            raise FixtureInputError(f"{context}: field {name!r} must be a string")
    date_text = str(values["date"]).strip()
    if _DATE_PATTERN.fullmatch(date_text) is None:
        raise FixtureInputError(f"{context}: invalid date {date_text!r}; expected YYYY-MM-DD")
    try:
        fixture_date = date.fromisoformat(date_text)
    except ValueError as exc:
        raise FixtureInputError(
            f"{context}: invalid date {date_text!r}; expected YYYY-MM-DD"
        ) from exc
    try:
        return Fixture(
            fixture_date=fixture_date,
            league_code=str(values["league"]).strip(),
            home_team=str(values["home_team"]).strip(),
            away_team=str(values["away_team"]).strip(),
        )
    except DomainError as exc:
        raise FixtureInputError(f"{context}: {exc}") from exc
