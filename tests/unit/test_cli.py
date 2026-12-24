"""CLI surface: commands exist, stubs fail loudly, real commands work offline."""

import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from match_engine.adapters.persistence.sqlite import SqliteMatchRepository
from match_engine.application.dtos import IngestRecord, IngestStatus
from match_engine.cli import app
from match_engine.config.settings import get_settings
from match_engine.domain.models import League, Match, Odds, Season, make_match_id

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()

ALL_COMMANDS = (
    "ingest",
    "db-info",
    "ratings",
    "train",
    "evaluate",
    "context",
    "predict",
    "backtest",
    "version",
)
STUB_COMMANDS = ("context", "predict", "backtest")


def _seed_database(data_dir: Path) -> None:
    repository = SqliteMatchRepository(data_dir / "match_engine.db")
    repository.migrate()
    league = League(code="E0", name="English Premier League", country="England")
    season = Season(label="2023/24", code="2324")
    matches = (
        Match(
            match_id=make_match_id("E0", "2023/24", date(2023, 8, 12), "Arsenal", "Chelsea"),
            league_code="E0",
            season="2023/24",
            match_date=date(2023, 8, 12),
            home_team="Arsenal",
            away_team="Chelsea",
            home_goals=2,
            away_goals=0,
            odds=Odds(2.0, 3.4, 4.1),
            odds_source="B365",
        ),
        Match(
            match_id=make_match_id("E0", "2023/24", date(2023, 8, 19), "Chelsea", "Liverpool"),
            league_code="E0",
            season="2023/24",
            match_date=date(2023, 8, 19),
            home_team="Chelsea",
            away_team="Liverpool",
            home_goals=1,
            away_goals=1,
            odds=Odds(2.5, 3.2, 2.9),
            odds_source="B365",
        ),
    )
    repository.save_season(
        league,
        season,
        matches,
        IngestRecord(
            league_code="E0",
            season="2023/24",
            source_url="https://example.test/2324/E0.csv",
            file_sha256="a" * 64,
            byte_size=100,
            row_count=2,
            missing_odds_rows=0,
            status=IngestStatus.COMPLETED,
            fetched_at=datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
            error=None,
        ),
    )


def _seed_two_seasons(data_dir: Path) -> None:
    repository = SqliteMatchRepository(data_dir / "match_engine.db")
    repository.migrate()
    league = League(code="E0", name="English Premier League", country="England")
    for season_label, season_code, year in (
        ("2022/23", "2223", 2022),
        ("2023/24", "2324", 2023),
    ):
        season = Season(label=season_label, code=season_code)
        fixtures = (
            ("Arsenal", "Chelsea", 2, 0, date(year, 8, 1)),
            ("Liverpool", "Everton", 1, 1, date(year, 8, 5)),
            ("Man City", "Spurs", 3, 1, date(year, 8, 10)),
            ("Leeds", "Wolves", 0, 2, date(year, 8, 15)),
        )
        matches = tuple(
            Match(
                match_id=make_match_id("E0", season_label, day, home, away),
                league_code="E0",
                season=season_label,
                match_date=day,
                home_team=home,
                away_team=away,
                home_goals=home_goals,
                away_goals=away_goals,
                odds=Odds(2.0, 3.4, 4.1),
                odds_source="B365",
            )
            for home, away, home_goals, away_goals, day in fixtures
        )
        repository.save_season(
            league,
            season,
            matches,
            IngestRecord(
                league_code="E0",
                season=season_label,
                source_url=f"https://example.test/{season_code}/E0.csv",
                file_sha256=season_code.rjust(64, "a"),
                byte_size=100,
                row_count=len(matches),
                missing_odds_rows=0,
                status=IngestStatus.COMPLETED,
                fetched_at=datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
                error=None,
            ),
        )


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("MATCH_ENGINE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MATCH_ENGINE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MATCH_ENGINE_REPORTS_DIR", str(tmp_path / "reports"))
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
    assert "Schema version: 2" in result.output
    assert "Matches: 0" in result.output
    assert "No matches ingested yet." in result.output
    assert "Latest Elo run: none" in result.output
    assert (_isolated_settings / "match_engine.db").exists()


def test_ingest_unknown_league_fails_fast_with_actionable_message() -> None:
    result = runner.invoke(app, ["ingest", "--league", "XX"])

    assert result.exit_code == 1
    assert "unknown league code: XX" in result.output
    assert "E0" in result.output


def test_ratings_help_documents_options() -> None:
    result = runner.invoke(app, ["ratings", "--help"])

    assert result.exit_code == 0
    for option in ("--top", "--k-factor", "--home-advantage", "--season-regression", "--mov"):
        assert option in result.output


def test_ratings_on_empty_database_reports_actionable_error() -> None:
    result = runner.invoke(app, ["ratings"])

    assert result.exit_code == 1
    assert "no matches stored" in result.output
    assert "match-engine ingest" in result.output


def test_ratings_prints_report_and_records_run(_isolated_settings: Path) -> None:
    _seed_database(_isolated_settings)

    result = runner.invoke(app, ["ratings", "--top", "2"])

    assert result.exit_code == 0, result.output
    assert (
        "Computed Elo ratings: 2 matches -> 4 snapshots, 3 teams, 0 season regressions"
        in result.output
    )
    assert (
        "Config: K=20, home_advantage=60, season_regression=0.25, margin_of_victory=True"
        in result.output
    )
    assert "Highest:" in result.output
    assert "Lowest:" in result.output
    assert "E0 top 2 of 3 teams (final rating):" in result.output
    assert "Arsenal" in result.output

    info = runner.invoke(app, ["db-info"])
    assert info.exit_code == 0, info.output
    assert "Schema version: 2" in info.output
    assert "Latest Elo run:" in info.output
    assert "2 matches, 4 snapshots" in info.output
    assert '"k_factor": 20.0' in info.output


def test_ratings_accepts_overrides_and_validates_them(_isolated_settings: Path) -> None:
    _seed_database(_isolated_settings)

    result = runner.invoke(
        app,
        [
            "ratings",
            "--k-factor",
            "40",
            "--home-advantage",
            "0",
            "--season-regression",
            "0.5",
            "--no-mov",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (
        "Config: K=40, home_advantage=0, season_regression=0.5, margin_of_victory=False"
        in result.output
    )
    conn = sqlite3.connect(_isolated_settings / "match_engine.db")
    try:
        row = conn.execute("SELECT config_json FROM elo_runs ORDER BY id DESC LIMIT 1").fetchone()
    finally:
        conn.close()
    assert row is not None
    config = json.loads(row[0])
    assert config["k_factor"] == 40.0
    assert config["home_advantage"] == 0.0
    assert config["season_regression"] == 0.5
    assert config["margin_of_victory"] is False

    bad = runner.invoke(app, ["ratings", "--k-factor", "-1"])
    assert bad.exit_code == 1
    assert "k_factor must be >= 0" in bad.output


def test_train_help_documents_seed_option() -> None:
    result = runner.invoke(app, ["train", "--help"])

    assert result.exit_code == 0
    assert "--seed" in result.output


def test_train_on_empty_database_reports_actionable_error() -> None:
    result = runner.invoke(app, ["train"])

    assert result.exit_code == 1
    assert "no matches stored" in result.output
    assert "match-engine ingest" in result.output


def test_train_without_ratings_reports_actionable_error(
    _isolated_settings: Path,
) -> None:
    _seed_database(_isolated_settings)

    result = runner.invoke(app, ["train"])

    assert result.exit_code == 1
    assert "no Elo ratings stored" in result.output
    assert "match-engine ratings" in result.output


def test_evaluate_without_trained_model_reports_actionable_error() -> None:
    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 1
    assert "no trained model found" in result.output
    assert "match-engine train" in result.output


def test_train_and_evaluate_end_to_end(_isolated_settings: Path, tmp_path: Path) -> None:
    _seed_two_seasons(_isolated_settings)
    ratings = runner.invoke(app, ["ratings"])
    assert ratings.exit_code == 0, ratings.output

    result = runner.invoke(app, ["train", "--seed", "7"])

    assert result.exit_code == 0, result.output
    assert "Trained model run: train-" in result.output
    assert "Config: model=" in result.output
    assert "seed=7, folds=1" in result.output
    assert "Walk-forward folds (selected config):" in result.output
    assert "2023/24" in result.output
    assert "Model & calibration experiments (pooled):" in result.output
    assert "model=multinomial,calibration=none" in result.output
    assert "Feature experiments:" in result.output
    assert "recent_form" in result.output
    assert "Model artifact: " in result.output

    artifacts_dir = tmp_path / "artifacts"
    metadata_files = sorted(artifacts_dir.glob("*/metadata.json"))
    assert len(metadata_files) == 1
    metadata = json.loads(metadata_files[0].read_text(encoding="utf-8"))
    assert metadata["seed"] == 7
    assert metadata["fold_count"] == 1
    assert metadata_files[0].with_name("model.joblib").is_file()
    assert (tmp_path / "reports" / "reliability.csv").is_file()
    assert (tmp_path / "reports" / "reliability.png").is_file()
    run_id = str(metadata["run_id"])

    evaluated = runner.invoke(app, ["evaluate"])

    assert evaluated.exit_code == 0, evaluated.output
    assert f"Evaluation for model run: {run_id}" in evaluated.output
    assert "Selected model (pooled out-of-sample):" in evaluated.output
    assert "Frequency baseline (pooled):" in evaluated.output
    assert "Walk-forward folds (selected config):" in evaluated.output
    assert "Feature experiments:" in evaluated.output
