"""Backtest report writer tests: markdown/csv/png artifacts and determinism."""

from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

from match_engine.adapters.reporting.backtest import FileBacktestReportWriter
from match_engine.application.dtos import (
    BacktestBet,
    BacktestBettingGroup,
    BacktestFoldSummary,
    BacktestGroupSummary,
    BacktestMarginRow,
    BacktestReport,
    BacktestThresholdRow,
    BettingSummary,
    ReliabilityPoint,
)
from match_engine.domain.models import Outcome
from match_engine.domain.tiers import ConfidenceTier

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


def _summary(
    *,
    bets: int = 2,
    wins: int = 1,
    profit: float = 0.5,
    roi: float | None = 0.25,
    fair_roi: float | None = 0.3,
) -> BettingSummary:
    return BettingSummary(
        matches=4,
        matches_with_odds=3,
        missing_odds=1,
        bets=bets,
        wins=wins,
        hit_rate=wins / bets if bets else None,
        total_staked=float(bets),
        profit=profit,
        roi=roi,
        average_odds=2.5 if bets else None,
        average_margin=0.05,
        average_ev_offered=0.1 if bets else None,
        average_ev_fair=0.15 if bets else None,
        fair_profit=profit + 0.1,
        fair_roi=fair_roi,
        max_drawdown=1.0 if bets else 0.0,
        longest_losing_run=1 if bets else 0,
    )


def _bet(*, policy: str, outcome: Outcome, won: bool, profit: float) -> BacktestBet:
    return BacktestBet(
        policy=policy,
        threshold=0.05 if policy == "value" else None,
        match_id=f"m-{policy}",
        fixture_date=date(2024, 8, 10),
        league_code="E0",
        season="2024/25",
        home_team="Arsenal",
        away_team="Chelsea",
        predicted_outcome=outcome,
        predicted_probability=0.6,
        odds=2.5,
        fair_odds=2.625,
        margin=0.05,
        ev_offered=0.5,
        ev_fair=0.575,
        won=won,
        profit=profit,
        fair_profit=profit + 0.125 if won else -1.0,
        confidence_tier=ConfidenceTier.MEDIUM,
    )


def _report() -> BacktestReport:
    pooled = BacktestGroupSummary(
        key="pooled",
        matches=4,
        log_loss=1.0,
        brier=0.6,
        accuracy=0.5,
        missing_odds=1,
        average_margin=0.05,
    )
    league = replace(pooled, key="E0")
    season = replace(pooled, key="2024/25")
    tier = replace(pooled, key="MEDIUM")
    all_bets = (
        _bet(policy="all", outcome=Outcome.HOME, won=True, profit=1.5),
        _bet(policy="all", outcome=Outcome.AWAY, won=False, profit=-1.0),
    )
    value_bets = (
        _bet(policy="value", outcome=Outcome.DRAW, won=False, profit=-1.0),
        _bet(policy="value", outcome=Outcome.HOME, won=True, profit=1.5),
    )
    all_summary = _summary()
    value_summary = _summary()
    return BacktestReport(
        generated_at=NOW,
        model_run_id="train-20261224T120000000000Z",
        model_git_sha="abc123",
        model_kind="multinomial",
        model_calibration="sigmoid",
        feature_names=("elo_diff", "home_advantage"),
        policy="both",
        value_threshold=0.05,
        threshold_grid=(0.0, 0.02, 0.05, 0.10),
        margin_grid=(0.0, 0.05, 0.10),
        league_codes=("E0",),
        season_labels=("2024/25",),
        reproduction_checked=True,
        folds=(
            BacktestFoldSummary(
                fold=1,
                test_season="2024/25",
                train_matches=10,
                matches=4,
                log_loss=1.0,
                brier=0.6,
                accuracy=0.5,
                missing_odds=1,
            ),
        ),
        pooled=pooled,
        expected_calibration_error=0.0123,
        reliability_points=(
            ReliabilityPoint("home", 0.4, 0.5, 10, 0.45, 0.42),
            ReliabilityPoint("draw", 0.2, 0.3, 8, 0.25, 0.27),
            ReliabilityPoint("away", 0.1, 0.2, 5, 0.15, 0.14),
        ),
        leagues=(league,),
        seasons=(season,),
        tiers=(tier,),
        all_pooled=all_summary,
        all_leagues=(BacktestBettingGroup("E0", all_summary),),
        value_pooled=value_summary,
        value_leagues=(BacktestBettingGroup("E0", value_summary),),
        value_seasons=(BacktestBettingGroup("2024/25", value_summary),),
        value_tiers=(BacktestBettingGroup("MEDIUM", value_summary),),
        threshold_sensitivity=(
            BacktestThresholdRow(0.0, _summary(bets=3, wins=1, profit=-0.5, roi=-0.1667)),
            BacktestThresholdRow(0.05, value_summary),
            BacktestThresholdRow(0.10, _summary(bets=0, wins=0, profit=0.0, roi=None)),
        ),
        margin_sensitivity=(
            BacktestMarginRow(0.0, _summary(bets=3, wins=2, profit=1.0, roi=0.3333)),
            BacktestMarginRow(0.10, _summary(bets=1, wins=1, profit=0.5, roi=0.5)),
        ),
        bets=all_bets + value_bets,
    )


def test_writer_emits_all_markdown_csv_and_png_artifacts(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    writer = FileBacktestReportWriter(reports_dir)

    paths = writer.write(_report())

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
    expected_png = {
        "backtest_reliability.png",
        "backtest_roi_by_league.png",
        "backtest_cumulative_pnl.png",
    }
    assert Path(paths.summary_path).name == "backtest_summary.md"
    assert Path(paths.summary_path).is_file()
    assert {Path(path).name for path in paths.csv_paths} == expected_csv
    assert {Path(path).name for path in paths.png_paths} == expected_png
    assert all(Path(path).is_file() for path in paths.csv_paths)
    for png_name in expected_png:
        content = (reports_dir / png_name).read_bytes()
        assert content.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(content) > 1000
    assert not list(reports_dir.glob("*.part"))

    markdown = Path(paths.summary_path).read_text(encoding="utf-8")
    for expected in (
        "# Backtest report",
        "Model: run=train-20261224T120000000000Z, kind=multinomial",
        "Policy selection: both",
        "Primary value threshold θ: 0.05",
        "Phase 3 reproducibility: checked",
        "LLM context: excluded from historical simulation",
        "## Policy A — model vs results",
        "| Fold | Test season |",
        "### Per league",
        "### Per season",
        "### Per confidence tier",
        "## Policy all — 1-unit flat stake on the predicted outcome",
        "## Policy value — EV > θ (0.05)",
        "### Threshold sensitivity (pooled)",
        "### Hypothetical margin sensitivity (pooled, primary θ)",
        "### By league",
        "## Reading these results",
    ):
        assert expected in markdown

    folds = (reports_dir / "backtest_folds.csv").read_text(encoding="utf-8").splitlines()
    assert folds[0] == (
        "fold,test_season,train_matches,matches,log_loss,brier,accuracy,missing_odds"
    )
    assert len(folds) == 2
    assert folds[1].startswith("1,2024/25,10,4,1.00000000")

    leagues = (reports_dir / "backtest_leagues.csv").read_text(encoding="utf-8").splitlines()
    assert leagues[0] == "key,matches,log_loss,brier,accuracy,missing_odds,average_margin"
    assert leagues[1].startswith("E0,4,1.00000000,0.60000000,0.50000000,1,")

    calibration = (
        (reports_dir / "backtest_calibration.csv").read_text(encoding="utf-8").splitlines()
    )
    assert calibration[0] == ("outcome,bin_lower,bin_upper,count,mean_predicted,observed_rate")
    assert [line.split(",")[0] for line in calibration[1:]] == ["home", "draw", "away"]

    value_leagues = (
        (reports_dir / "backtest_value_leagues.csv").read_text(encoding="utf-8").splitlines()
    )
    assert value_leagues[0].startswith("key,matches,matches_with_odds,missing_odds,bets")
    assert value_leagues[1].startswith("E0,4,3,1,2,1,0.50000000")

    sensitivity = (
        (reports_dir / "backtest_threshold_sensitivity.csv")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert sensitivity[0].startswith("value,matches,matches_with_odds")
    assert [line.split(",")[0] for line in sensitivity[1:]] == [
        "0.000000",
        "0.050000",
        "0.100000",
    ]
    margin = (
        (reports_dir / "backtest_margin_sensitivity.csv").read_text(encoding="utf-8").splitlines()
    )
    assert [line.split(",")[0] for line in margin[1:]] == ["0.000000", "0.100000"]

    bets = (reports_dir / "backtest_bets.csv").read_text(encoding="utf-8").splitlines()
    assert bets[0].startswith("policy,threshold,match_id,fixture_date")
    assert len(bets) == 5
    assert [line.split(",")[0] for line in bets[1:]] == ["all", "all", "value", "value"]

    # Writing the same frozen report again produces identical text files.
    before = {
        path.name: path.read_text(encoding="utf-8")
        for path in reports_dir.iterdir()
        if path.suffix in {".md", ".csv"}
    }
    writer.write(_report())
    after = {
        path.name: path.read_text(encoding="utf-8")
        for path in reports_dir.iterdir()
        if path.suffix in {".md", ".csv"}
    }
    assert before == after


def test_writer_handles_no_bets_and_unchecked_reproduction(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    report = _report()
    report = replace(
        report,
        policy="some",
        reproduction_checked=False,
        all_pooled=None,
        all_leagues=(),
        value_pooled=None,
        value_leagues=(),
        value_seasons=(),
        value_tiers=(),
        threshold_sensitivity=(),
        margin_sensitivity=(),
        bets=(),
    )

    paths = FileBacktestReportWriter(reports_dir).write(report)

    assert "not checked" in Path(paths.summary_path).read_text(encoding="utf-8")
    assert (reports_dir / "backtest_roi_by_league.png").is_file()
    assert (reports_dir / "backtest_cumulative_pnl.png").is_file()
    assert (reports_dir / "backtest_bets.csv").read_text(encoding="utf-8").count("\n") == 1
