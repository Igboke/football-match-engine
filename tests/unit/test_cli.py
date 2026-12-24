"""CLI surface: commands exist, stubs fail loudly, real commands work offline."""

import csv
import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

import match_engine.composition as composition
from match_engine.adapters.persistence.sqlite import SqliteMatchRepository
from match_engine.application.dtos import FixtureNews, IngestRecord, IngestStatus
from match_engine.cli import app
from match_engine.config.settings import get_settings
from match_engine.domain.models import (
    ContextSignal,
    Fixture,
    League,
    Match,
    NewsItem,
    Odds,
    Season,
    make_match_id,
)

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
    assert "Schema version: 4" in result.output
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
    assert "Schema version: 4" in info.output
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


class _FakeNewsProvider:
    def __init__(self, *, raw_dir: Path) -> None:
        del raw_dir
        self.news = FixtureNews(
            home_items=(
                NewsItem(
                    title="Arsenal striker returns to training",
                    url="https://news.example.test/a",
                    source="Example Sports",
                    published_at=datetime(2026, 12, 21, 10, 0, tzinfo=UTC),
                    summary="Back in full training.",
                ),
                NewsItem(
                    title="Manager backs young midfielder",
                    url="https://news.example.test/b",
                    source="Example Sports",
                    published_at=datetime(2026, 12, 22, 9, 0, tzinfo=UTC),
                    summary="No fresh injuries.",
                ),
            ),
            away_items=(
                NewsItem(
                    title="Chelsea defender suspended",
                    url="https://news.example.test/c",
                    source="Example Sports",
                    published_at=datetime(2026, 12, 22, 11, 0, tzinfo=UTC),
                    summary="One-match ban confirmed.",
                ),
            ),
        )

    def fetch(self, fixture: Fixture) -> FixtureNews:
        del fixture
        return self.news


class _FakeContextScorer:
    def __init__(self) -> None:
        self.calls = 0

    def score(
        self,
        fixture: Fixture,
        news: FixtureNews,
        *,
        content_hash: str,
    ) -> ContextSignal:
        del fixture, news
        self.calls += 1
        return ContextSignal(
            home_score=2,
            away_score=-1,
            reasoning="Home striker returns while the away defender is suspended.",
            source="gemini",
            model="gemini-2.5-flash",
            created_at=datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
            content_hash=content_hash,
        )


def test_context_requires_a_fixture() -> None:
    result = runner.invoke(app, ["context"])

    assert result.exit_code == 1
    assert "provide at least one --fixture" in result.output


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("not-a-fixture", "expected 'YYYY-MM-DD|LEAGUE|HOME|AWAY'"),
        ("2026-13-40|E0|Arsenal|Chelsea", "invalid fixture date"),
        ("2026-12-26|E0|Arsenal|Arsenal", "must differ"),
    ],
)
def test_context_rejects_invalid_fixture_spec(raw: str, message: str) -> None:
    result = runner.invoke(app, ["context", "--fixture", raw])

    assert result.exit_code == 1
    assert message in result.output


def test_context_renders_signal_and_second_run_is_cached_offline(
    _isolated_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scorer = _FakeContextScorer()
    monkeypatch.setattr(composition, "RssNewsProvider", _FakeNewsProvider)
    monkeypatch.setattr(composition, "build_context_scorer", lambda settings: scorer)
    fixture = "2026-12-26|E0|Arsenal|Chelsea"

    first = runner.invoke(app, ["context", "--fixture", fixture])

    assert first.exit_code == 0, first.output
    assert "Fixture: 2026-12-26 E0 Arsenal vs Chelsea" in first.output
    assert "News: home=2 items, away=1 items" in first.output
    assert (
        "Context signal: home=+2, away=-1 (source=gemini, model=gemini-2.5-flash, cache=miss)"
        in first.output
    )
    assert "Reasoning: Home striker returns while the away defender is suspended." in first.output
    assert "Log-odds shift: +0.240" in first.output
    assert "Content hash: " in first.output
    assert scorer.calls == 1

    second = runner.invoke(app, ["context", "--fixture", fixture])

    assert second.exit_code == 0, second.output
    assert "cache=hit" in second.output
    assert "Log-odds shift: +0.240" in second.output
    assert scorer.calls == 1
    assert (_isolated_settings / "match_engine.db").exists()


def test_context_supports_repeated_fixtures(
    _isolated_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del _isolated_settings
    scorer = _FakeContextScorer()
    monkeypatch.setattr(composition, "RssNewsProvider", _FakeNewsProvider)
    monkeypatch.setattr(composition, "build_context_scorer", lambda settings: scorer)

    result = runner.invoke(
        app,
        [
            "context",
            "--fixture",
            "2026-12-26|E0|Arsenal|Chelsea",
            "--fixture",
            "2026-12-27|SP1|Real Madrid|Sevilla",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Arsenal vs Chelsea" in result.output
    assert "Real Madrid vs Sevilla" in result.output
    assert scorer.calls == 2


class _RecordingNewsProvider(_FakeNewsProvider):
    instances: list["_RecordingNewsProvider"] = []

    def __init__(self, *, raw_dir: Path) -> None:
        super().__init__(raw_dir=raw_dir)
        self.fetched: list[Fixture] = []
        _RecordingNewsProvider.instances.append(self)

    def fetch(self, fixture: Fixture) -> FixtureNews:
        self.fetched.append(fixture)
        return super().fetch(fixture)


def _write_fixture_csv(path: Path, rows: list[str]) -> Path:
    path.write_text(
        "date,league,home_team,away_team,note\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    return path


def _metadata_path(tmp_path: Path) -> Path:
    metadata_files = sorted((tmp_path / "artifacts").glob("*/metadata.json"))
    assert len(metadata_files) == 1
    return metadata_files[0]


def _predictions_rows(db_path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(
            "SELECT predicted_at, fixture_date, league_code, home_team, away_team, "
            "model_run_id, base_home, base_draw, base_away, final_home, final_draw, "
            "final_away, predicted_outcome, confidence_tier, context_home_score, "
            "context_away_score, context_source, context_model, context_cache_hit, "
            "log_odds_shift, provisional, provisional_reasons, data_as_of, "
            "what_would_change_this FROM predictions ORDER BY id"
        ).fetchall()
    finally:
        conn.close()


def test_predict_end_to_end_offline_renders_reports_persists_and_appends(
    _isolated_settings: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MATCH_ENGINE_LLM_PROVIDER", "none")
    monkeypatch.setenv("MATCH_ENGINE_GEMINI_API_KEY", "")
    get_settings.cache_clear()
    _RecordingNewsProvider.instances = []
    monkeypatch.setattr(composition, "RssNewsProvider", _RecordingNewsProvider)

    _seed_two_seasons(_isolated_settings)
    ratings = runner.invoke(app, ["ratings"])
    assert ratings.exit_code == 0, ratings.output
    trained = runner.invoke(app, ["train", "--seed", "7"])
    assert trained.exit_code == 0, trained.output
    metadata = json.loads(_metadata_path(tmp_path).read_text(encoding="utf-8"))
    run_id = str(metadata["run_id"])

    fixtures_path = _write_fixture_csv(
        tmp_path / "fixtures.csv",
        [
            "2026-12-26,E0,Arsenal,Chelsea,derby",
            "2026-12-27,E0,Liverpool,Everton,rivalry",
            "2026-12-28,E0,Newcastle,Arsenal,newly promoted",
        ],
    )

    result = runner.invoke(app, ["predict", "--fixtures", str(fixtures_path)])

    assert result.exit_code == 0, result.output
    output = result.output
    assert "Prediction sheet: 3 prediction(s), 0 skipped" in output
    assert (
        f"Model: run={run_id}, kind={metadata['model_kind']}, "
        f"calibration={metadata['calibration']}, git={metadata['git_sha']}" in output
    )
    assert "Tier thresholds: HIGH >= 0.60, MEDIUM >= 0.45, LOW below" in output
    assert "Adjustment: shift = clip(0.08 * (home_score - away_score), +/-0.3) log-odds" in output
    assert "Ranked predictions:" in output
    assert "base H/D/A:" in output
    assert "final H/D/A:" in output
    assert "context: home=+0, away=+0, shift=+0.000, source=null, model=none, cache=miss" in output
    assert "Reasoning: llm_unavailable" in output
    assert "What would change this: llm_unavailable [context: null/none, scored " in output
    assert "PROVISIONAL" in output
    assert "provisional reasons: missing_home_elo" in output
    assert "Skipped fixtures:" not in output
    assert f"JSON report: {tmp_path / 'reports' / 'predictions.json'}" in output
    assert f"CSV report: {tmp_path / 'reports' / 'predictions.csv'}" in output
    assert "Persisted 3 prediction(s) in predictions table." in output

    json_path = tmp_path / "reports" / "predictions.json"
    csv_path = tmp_path / "reports" / "predictions.csv"
    assert json_path.is_file() and csv_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["model"] == {
        "run_id": run_id,
        "kind": metadata["model_kind"],
        "calibration": metadata["calibration"],
        "git_sha": metadata["git_sha"],
    }
    assert payload["tier_thresholds"] == {"HIGH": 0.6, "MEDIUM": 0.45}
    assert payload["adjustment"] == {
        "log_odds_per_point": 0.08,
        "max_log_odds_shift": 0.3,
    }
    assert payload["skipped"] == []
    predictions = payload["predictions"]
    assert [item["rank"] for item in predictions] == [1, 2, 3]
    ordered_by_rank = sorted(
        predictions,
        key=lambda item: (
            -max(item["final_probabilities"].values()),
            item["fixture_date"],
            item["league_code"],
            item["home_team"],
            item["away_team"],
        ),
    )
    assert predictions == ordered_by_rank
    for item in predictions:
        base = item["base_probabilities"]
        final = item["final_probabilities"]
        assert base == final
        assert sum(final.values()) == pytest.approx(1.0)
        top = max(final.values())
        expected_tier = "HIGH" if top >= 0.60 else "MEDIUM" if top >= 0.45 else "LOW"
        assert item["confidence_tier"] == expected_tier
        assert item["predicted_outcome"] in {"home", "draw", "away"}
        assert item["context"]["source"] == "null"
        assert item["context"]["model"] == "none"
        assert item["context"]["home_score"] == 0
        assert item["context"]["away_score"] == 0
        assert item["context"]["reasoning"] == "llm_unavailable"
        assert item["context"]["cache_hit"] is False
        assert len(item["context"]["content_hash"]) == 64
        assert item["log_odds_shift"] == 0.0
        assert item["model_run_id"] == run_id
        assert item["model_git_sha"] == metadata["git_sha"]
        assert item["predicted_at"] == payload["generated_at"]
        assert item["data_as_of"] == "2023-08-15"

    provisional = next(item for item in predictions if item["home_team"] == "Newcastle")
    regular = next(item for item in predictions if item["home_team"] == "Arsenal")
    assert provisional["provisional"] is True
    assert provisional["provisional_reasons"] == ["missing_home_elo"]
    assert provisional["what_would_change_this"].endswith(" [provisional: missing_home_elo]")
    assert regular["provisional"] is False
    assert regular["provisional_reasons"] == []
    assert regular["fixture_date"] == "2026-12-26"

    with open(csv_path, newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.reader(handle))
    assert len(csv_rows) == 4
    assert csv_rows[0][0:7] == [
        "rank",
        "fixture_date",
        "league_code",
        "home_team",
        "away_team",
        "predicted_outcome",
        "confidence_tier",
    ]
    assert {row[3] for row in csv_rows[1:]} == {"Arsenal", "Liverpool", "Newcastle"}

    rows = _predictions_rows(_isolated_settings / "match_engine.db")
    assert len(rows) == 3
    assert [row["home_team"] for row in rows] == [item["home_team"] for item in predictions]
    assert all(row["model_run_id"] == run_id for row in rows)
    assert all(row["context_source"] == "null" for row in rows)
    assert all(row["context_model"] == "none" for row in rows)
    assert all(row["context_cache_hit"] == 0 for row in rows)
    assert all(row["log_odds_shift"] == 0.0 for row in rows)
    assert [row["provisional"] for row in rows] == [
        1 if item["provisional"] else 0 for item in predictions
    ]
    assert [json.loads(row["provisional_reasons"]) for row in rows] == [
        item["provisional_reasons"] for item in predictions
    ]
    assert all(row["data_as_of"] == "2023-08-15" for row in rows)
    assert [row["what_would_change_this"] for row in rows] == [
        item["what_would_change_this"] for item in predictions
    ]

    # A rerun appends new prediction rows but overwrites the latest report files.
    again = runner.invoke(app, ["predict", "--fixtures", str(fixtures_path)])
    assert again.exit_code == 0, again.output
    assert len(_predictions_rows(_isolated_settings / "match_engine.db")) == 6
    rewritten = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(rewritten["predictions"]) == 3
    with open(csv_path, newline="", encoding="utf-8") as handle:
        assert len(list(csv.reader(handle))) == 4


def test_predict_missing_elo_skip_reports_skipped_without_news_or_persistence(
    _isolated_settings: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MATCH_ENGINE_LLM_PROVIDER", "none")
    monkeypatch.setenv("MATCH_ENGINE_GEMINI_API_KEY", "")
    get_settings.cache_clear()
    _RecordingNewsProvider.instances = []
    monkeypatch.setattr(composition, "RssNewsProvider", _RecordingNewsProvider)
    _seed_two_seasons(_isolated_settings)
    assert runner.invoke(app, ["ratings"]).exit_code == 0
    assert runner.invoke(app, ["train", "--seed", "7"]).exit_code == 0
    fixtures_path = _write_fixture_csv(
        tmp_path / "fixtures.csv",
        [
            "2026-12-26,E0,Newcastle,Arsenal,newly promoted",
            "2026-12-27,E0,Liverpool,Everton,rivalry",
        ],
    )

    result = runner.invoke(
        app,
        ["predict", "--fixtures", str(fixtures_path), "--missing-elo", "skip"],
    )

    assert result.exit_code == 0, result.output
    assert "Prediction sheet: 1 prediction(s), 1 skipped" in result.output
    assert "Skipped fixtures:" in result.output
    assert "2026-12-26 E0 Newcastle vs Arsenal: missing_home_elo" in result.output
    assert "Persisted 1 prediction(s) in predictions table." in result.output
    payload = json.loads((tmp_path / "reports" / "predictions.json").read_text(encoding="utf-8"))
    assert len(payload["predictions"]) == 1
    assert payload["predictions"][0]["home_team"] == "Liverpool"
    assert payload["skipped"] == [
        {
            "fixture_date": "2026-12-26",
            "league_code": "E0",
            "home_team": "Newcastle",
            "away_team": "Arsenal",
            "reason": "missing_home_elo",
        }
    ]
    rows = _predictions_rows(_isolated_settings / "match_engine.db")
    assert [row["home_team"] for row in rows] == ["Liverpool"]
    assert len(_RecordingNewsProvider.instances) == 1
    assert [fixture.home_team for fixture in _RecordingNewsProvider.instances[0].fetched] == [
        "Liverpool"
    ]

    only_skipped = _write_fixture_csv(
        tmp_path / "only-skipped.csv",
        ["2026-12-28,E0,Newcastle,Arsenal,still no rating"],
    )
    skipped = runner.invoke(
        app,
        ["predict", "--fixtures", str(only_skipped), "--missing-elo", "skip"],
    )
    assert skipped.exit_code == 0, skipped.output
    assert "Prediction sheet: 0 prediction(s), 1 skipped" in skipped.output
    assert "No predictions produced." in skipped.output
    assert len(_predictions_rows(_isolated_settings / "match_engine.db")) == 1
    payload = json.loads((tmp_path / "reports" / "predictions.json").read_text(encoding="utf-8"))
    assert payload["predictions"] == []
    assert len(payload["skipped"]) == 1
    assert _RecordingNewsProvider.instances[1].fetched == []


def test_predict_rejects_missing_option_and_invalid_missing_elo_policy(tmp_path: Path) -> None:
    missing = runner.invoke(app, ["predict"])
    assert missing.exit_code == 1
    assert "provide --fixtures PATH" in missing.output

    bad = runner.invoke(
        app,
        ["predict", "--fixtures", str(tmp_path / "fixtures.csv"), "--missing-elo", "maybe"],
    )
    assert bad.exit_code == 1
    assert "invalid --missing-elo 'maybe'" in bad.output


def test_predict_reports_fixture_input_and_prerequisite_errors(
    _isolated_settings: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MATCH_ENGINE_LLM_PROVIDER", "none")
    monkeypatch.setenv("MATCH_ENGINE_GEMINI_API_KEY", "")
    get_settings.cache_clear()
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("date,league,home_team,away_team\n", encoding="utf-8")
    empty = runner.invoke(app, ["predict", "--fixtures", str(empty_csv)])
    assert empty.exit_code == 1
    assert "contains no fixtures" in empty.output

    bad_csv = _write_fixture_csv(
        tmp_path / "bad.csv",
        ["2026-02-30,E0,Arsenal,Chelsea,bad date"],
    )
    bad = runner.invoke(app, ["predict", "--fixtures", str(bad_csv)])
    assert bad.exit_code == 1
    assert "row 2: invalid date '2026-02-30'" in bad.output

    valid_csv = _write_fixture_csv(
        tmp_path / "valid.csv",
        ["2026-12-26,E0,Arsenal,Chelsea,valid"],
    )
    no_model = runner.invoke(app, ["predict", "--fixtures", str(valid_csv)])
    assert no_model.exit_code == 1
    assert "no trained model found" in no_model.output
    assert "match-engine train" in no_model.output


def test_backtest_help_documents_filters_and_policy() -> None:
    result = runner.invoke(app, ["backtest", "--help"])

    assert result.exit_code == 0
    for option in ("--league", "--leagues", "--season", "--seasons", "--policy"):
        assert option in result.output


def test_backtest_errors_on_empty_database_and_missing_model(_isolated_settings: Path) -> None:
    empty = runner.invoke(app, ["backtest"])
    assert empty.exit_code == 1
    assert "no matches stored" in empty.output
    assert "match-engine ingest" in empty.output

    _seed_two_seasons(_isolated_settings)
    assert runner.invoke(app, ["ratings"]).exit_code == 0
    no_model = runner.invoke(app, ["backtest"])
    assert no_model.exit_code == 1
    assert "no trained model found" in no_model.output
    assert "match-engine train" in no_model.output


def test_backtest_end_to_end_offline_reproduces_phase3_and_writes_reports(
    _isolated_settings: Path,
    tmp_path: Path,
) -> None:
    _seed_two_seasons(_isolated_settings)
    assert runner.invoke(app, ["ratings"]).exit_code == 0
    trained = runner.invoke(app, ["train", "--seed", "7"])
    assert trained.exit_code == 0, trained.output
    metadata = json.loads(_metadata_path(tmp_path).read_text(encoding="utf-8"))
    run_id = str(metadata["run_id"])
    reports_dir = tmp_path / "reports"

    result = runner.invoke(app, ["backtest", "--policy", "value"])

    assert result.exit_code == 0, result.output
    output = result.output
    assert "Backtest complete: 4 matches, 1 folds" in output
    assert (
        f"Model: run={run_id}, kind={metadata['model_kind']}, "
        f"calibration={metadata['calibration']}, git={metadata['git_sha']}" in output
    )
    assert "Policy: value; value threshold theta=0.05" in output
    assert "Scope: leagues=E0; seasons=2023/24" in output
    assert "Phase 3 reproducibility: matched saved fold/pooled metrics" in output
    selected = metadata["selected_metrics"]
    assert (
        f"Model vs results (pooled): log_loss={selected['log_loss']:.5f}, "
        f"brier={selected['brier']:.5f}, accuracy={selected['accuracy']:.4f}, " in output
    )
    assert "Policy value theta=0.05 (pooled):" in output
    assert "Value bets by league (theta=0.05):" in output
    assert "Threshold sensitivity (pooled):" in output
    assert "Margin sensitivity (pooled, primary theta):" in output
    assert "Policy all (pooled):" not in output
    assert f"Summary report: {reports_dir / 'backtest_summary.md'}" in output
    assert "CSV reports: " in output
    assert "Charts: " in output

    summary_path = reports_dir / "backtest_summary.md"
    assert summary_path.is_file()
    summary = summary_path.read_text(encoding="utf-8")
    assert f"Model: run={run_id}" in summary
    assert "Policy selection: value" in summary
    assert "Phase 3 reproducibility: checked" in summary
    assert "LLM context: excluded from historical simulation" in summary
    assert "## Policy value — EV > θ (0.05)" in summary
    assert "## Policy all" not in summary

    expected_csv = {
        "backtest_folds.csv",
        "backtest_leagues.csv",
        "backtest_seasons.csv",
        "backtest_tiers.csv",
        "backtest_calibration.csv",
        "backtest_all_leagues.csv",
        "backtest_value_leagues.csv",
        "backtest_value_seasons.csv",
        "backtest_value_tiers.csv",
        "backtest_threshold_sensitivity.csv",
        "backtest_margin_sensitivity.csv",
        "backtest_bets.csv",
    }
    for name in expected_csv:
        assert (reports_dir / name).is_file(), name
    for name in (
        "backtest_reliability.png",
        "backtest_roi_by_league.png",
        "backtest_cumulative_pnl.png",
    ):
        assert (reports_dir / name).is_file(), name
        assert (reports_dir / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    folds = (reports_dir / "backtest_folds.csv").read_text(encoding="utf-8").splitlines()
    assert folds[0] == (
        "fold,test_season,train_matches,matches,log_loss,brier,accuracy,missing_odds"
    )
    fold_row = folds[1].split(",")
    assert fold_row[1] == "2023/24"
    saved_fold = metadata["selected_folds"][0]
    assert int(fold_row[2]) == saved_fold["train_matches"]
    assert int(fold_row[3]) == saved_fold["test_matches"]
    assert float(fold_row[4]) == pytest.approx(saved_fold["log_loss"])
    assert float(fold_row[5]) == pytest.approx(saved_fold["brier"])
    assert float(fold_row[6]) == pytest.approx(saved_fold["accuracy"])
    # No LLM/news call or database schema mutation happens in backtest.
    assert "backtest_bets.csv" in [path.name for path in reports_dir.iterdir()]
    assert not list(reports_dir.glob("*.part"))
    db = sqlite3.connect(_isolated_settings / "match_engine.db")
    try:
        assert db.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 4
        assert db.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 8
    finally:
        db.close()


def test_backtest_filters_accept_league_and_season_code(
    _isolated_settings: Path,
    tmp_path: Path,
) -> None:
    _seed_two_seasons(_isolated_settings)
    assert runner.invoke(app, ["ratings"]).exit_code == 0
    assert runner.invoke(app, ["train", "--seed", "7"]).exit_code == 0

    result = runner.invoke(
        app,
        [
            "backtest",
            "--leagues",
            "E0",
            "--seasons",
            "2324",
            "--policy",
            "all",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Policy: all; value threshold theta=0.05" in result.output
    assert "Scope: leagues=E0; seasons=2023/24" in result.output
    assert "Policy all (pooled):" in result.output
    assert "All-predictions bets by league:" in result.output
    assert "Policy value theta=0.05 (pooled):" not in result.output
    summary = (tmp_path / "reports" / "backtest_summary.md").read_text(encoding="utf-8")
    assert "Policy selection: all" in summary
    assert "## Policy all" in summary
    assert "## Policy value" not in summary


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--policy", "maybe"], "invalid --policy 'maybe'"),
        (["--leagues", "XX"], "unknown league code(s) for backtest: XX"),
        (["--seasons", "2022/23"], "season(s) not evaluable in backtest: 2022/23"),
        (["--seasons", "1999/00"], "unknown season(s): 1999/00"),
    ],
)
def test_backtest_rejects_invalid_filters_and_policy(
    _isolated_settings: Path,
    args: list[str],
    message: str,
) -> None:
    _seed_two_seasons(_isolated_settings)
    assert runner.invoke(app, ["ratings"]).exit_code == 0
    assert runner.invoke(app, ["train"]).exit_code == 0

    result = runner.invoke(app, ["backtest", *args])

    assert result.exit_code == 1
    assert message in result.output
