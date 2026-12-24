"""CLI surface: commands exist, stubs fail loudly until their phase lands."""

from typer.testing import CliRunner

from match_engine.cli import app

runner = CliRunner()

PLANNED_COMMANDS = (
    "ingest",
    "db-info",
    "ratings",
    "train",
    "context",
    "predict",
    "backtest",
    "version",
)


def test_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command in PLANNED_COMMANDS:
        assert command in result.output


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])

    assert "Usage" in result.output


def test_stub_commands_report_not_implemented() -> None:
    for command in ("ingest", "ratings", "train", "context", "predict", "backtest"):
        result = runner.invoke(app, [command])

        assert result.exit_code == 2, command
        assert "not implemented yet" in result.output, command


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.output.strip() == "match-engine 0.1.0"
