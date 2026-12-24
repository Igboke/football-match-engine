"""CLI surface: commands exist, stubs fail loudly, real commands work offline."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from match_engine.cli import app
from match_engine.config.settings import get_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()

ALL_COMMANDS = (
    "ingest",
    "db-info",
    "ratings",
    "train",
    "context",
    "predict",
    "backtest",
    "version",
)
STUB_COMMANDS = ("ratings", "train", "context", "predict", "backtest")


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("MATCH_ENGINE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MATCH_ENGINE_CONFIG_DIR", str(REPO_ROOT / "config"))
    get_settings.cache_clear()
    yield data_dir
    get_settings.cache_clear()


def test_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command in ALL_COMMANDS:
        assert command in result.output


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])

    assert "Usage" in result.output


def test_stub_commands_report_not_implemented() -> None:
    for command in STUB_COMMANDS:
        result = runner.invoke(app, [command])

        assert result.exit_code == 2, command
        assert "not implemented yet" in result.output, command


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.output.strip() == "match-engine 0.1.0"


def test_ingest_help_documents_options() -> None:
    result = runner.invoke(app, ["ingest", "--help"])

    assert result.exit_code == 0
    for option in ("--league", "--season", "--force"):
        assert option in result.output


def test_db_info_creates_migrated_database_and_reports_empty_state(
    _isolated_settings: Path,
) -> None:
    result = runner.invoke(app, ["db-info"])

    assert result.exit_code == 0, result.output
    assert "Schema version: 1" in result.output
    assert "Matches: 0" in result.output
    assert "No matches ingested yet." in result.output
    assert (_isolated_settings / "match_engine.db").exists()


def test_ingest_unknown_league_fails_fast_with_actionable_message() -> None:
    result = runner.invoke(app, ["ingest", "--league", "XX"])

    assert result.exit_code == 1
    assert "unknown league code: XX" in result.output
    assert "E0" in result.output
