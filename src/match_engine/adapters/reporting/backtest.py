"""Filesystem + matplotlib implementation of the ``BacktestReportWriter`` port.

Writes the fixed Phase 6 artifacts under ``reports/``: a markdown summary,
CSV tables (folds, Policy A groups, calibration, betting groups, sensitivity,
per-bet rows), and PNG charts (reliability, ROI by league with bet counts,
cumulative P&L). Every file is written to a ``.part`` temp path and atomically
renamed into place.
"""

import csv
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from match_engine.application.dtos import (
    BacktestBet,
    BacktestBettingGroup,
    BacktestGroupSummary,
    BacktestReport,
    BacktestReportPaths,
    BettingSummary,
)

_OUTCOME_ORDER: tuple[str, ...] = ("home", "draw", "away")
_OUTCOME_LABELS: dict[str, str] = {"home": "Home win", "draw": "Draw", "away": "Away win"}

_GROUP_COLUMNS: tuple[str, ...] = (
    "key",
    "matches",
    "log_loss",
    "brier",
    "accuracy",
    "missing_odds",
    "average_margin",
)
_FOLD_COLUMNS: tuple[str, ...] = (
    "fold",
    "test_season",
    "train_matches",
    "matches",
    "log_loss",
    "brier",
    "accuracy",
    "missing_odds",
)
_CALIBRATION_COLUMNS: tuple[str, ...] = (
    "outcome",
    "bin_lower",
    "bin_upper",
    "count",
    "mean_predicted",
    "observed_rate",
)
_BETTING_COLUMNS: tuple[str, ...] = (
    "key",
    "matches",
    "matches_with_odds",
    "missing_odds",
    "bets",
    "wins",
    "hit_rate",
    "total_staked",
    "profit",
    "roi",
    "average_odds",
    "average_margin",
    "average_ev_offered",
    "average_ev_fair",
    "fair_profit",
    "fair_roi",
    "max_drawdown",
    "longest_losing_run",
)
_SENSITIVITY_COLUMNS: tuple[str, ...] = (
    "value",
    "matches",
    "matches_with_odds",
    "missing_odds",
    "bets",
    "wins",
    "hit_rate",
    "total_staked",
    "profit",
    "roi",
    "average_odds",
    "average_margin",
    "average_ev_offered",
    "average_ev_fair",
    "fair_profit",
    "fair_roi",
    "max_drawdown",
    "longest_losing_run",
)
_BET_COLUMNS: tuple[str, ...] = (
    "policy",
    "threshold",
    "match_id",
    "fixture_date",
    "league_code",
    "season",
    "home_team",
    "away_team",
    "predicted_outcome",
    "predicted_probability",
    "odds",
    "fair_odds",
    "margin",
    "ev_offered",
    "ev_fair",
    "won",
    "profit",
    "fair_profit",
    "confidence_tier",
)


class FileBacktestReportWriter:
    """Write all Phase 6 backtest artifacts into ``reports_dir``."""

    def __init__(self, reports_dir: Path) -> None:
        self._reports_dir = reports_dir

    def write(self, report: BacktestReport) -> BacktestReportPaths:
        self._reports_dir.mkdir(parents=True, exist_ok=True)
        summary_path = self._reports_dir / "backtest_summary.md"
        csv_paths = {
            "folds": self._reports_dir / "backtest_folds.csv",
            "leagues": self._reports_dir / "backtest_leagues.csv",
            "seasons": self._reports_dir / "backtest_seasons.csv",
            "tiers": self._reports_dir / "backtest_tiers.csv",
            "calibration": self._reports_dir / "backtest_calibration.csv",
            "all_leagues": self._reports_dir / "backtest_all_leagues.csv",
            "value_leagues": self._reports_dir / "backtest_value_leagues.csv",
            "value_seasons": self._reports_dir / "backtest_value_seasons.csv",
            "value_tiers": self._reports_dir / "backtest_value_tiers.csv",
            "threshold": self._reports_dir / "backtest_threshold_sensitivity.csv",
            "margin": self._reports_dir / "backtest_margin_sensitivity.csv",
            "bets": self._reports_dir / "backtest_bets.csv",
        }
        png_paths = {
            "reliability": self._reports_dir / "backtest_reliability.png",
            "roi": self._reports_dir / "backtest_roi_by_league.png",
            "pnl": self._reports_dir / "backtest_cumulative_pnl.png",
        }

        _atomic_text(summary_path, _render_markdown(report))
        _atomic_text(csv_paths["folds"], _folds_csv(report))
        _atomic_text(csv_paths["leagues"], _groups_csv(report.leagues))
        _atomic_text(csv_paths["seasons"], _groups_csv(report.seasons))
        _atomic_text(csv_paths["tiers"], _groups_csv(report.tiers))
        _atomic_text(csv_paths["calibration"], _calibration_csv(report))
        _atomic_text(csv_paths["all_leagues"], _betting_groups_csv(report.all_leagues))
        _atomic_text(csv_paths["value_leagues"], _betting_groups_csv(report.value_leagues))
        _atomic_text(csv_paths["value_seasons"], _betting_groups_csv(report.value_seasons))
        _atomic_text(csv_paths["value_tiers"], _betting_groups_csv(report.value_tiers))
        _atomic_text(csv_paths["threshold"], _sensitivity_csv(report, kind="threshold"))
        _atomic_text(csv_paths["margin"], _sensitivity_csv(report, kind="margin"))
        _atomic_text(csv_paths["bets"], _bets_csv(report))

        _plot_reliability(png_paths["reliability"], report)
        _plot_roi_by_league(png_paths["roi"], report)
        _plot_cumulative_pnl(png_paths["pnl"], report)

        return BacktestReportPaths(
            summary_path=str(summary_path),
            csv_paths=tuple(str(path) for path in csv_paths.values()),
            png_paths=tuple(str(path) for path in png_paths.values()),
        )


def _atomic_text(path: Path, content: str) -> None:
    temp = path.with_name(path.name + ".part")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def _fmt(value: float | None, digits: int = 6) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.2f}%"


def _csv_text(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def _group_row(group: BacktestGroupSummary) -> list[object]:
    return [
        group.key,
        group.matches,
        f"{group.log_loss:.8f}",
        f"{group.brier:.8f}",
        f"{group.accuracy:.8f}",
        group.missing_odds,
        _fmt(group.average_margin, 8),
    ]


def _folds_csv(report: BacktestReport) -> str:
    rows = [
        [
            fold.fold,
            fold.test_season,
            fold.train_matches,
            fold.matches,
            f"{fold.log_loss:.8f}",
            f"{fold.brier:.8f}",
            f"{fold.accuracy:.8f}",
            fold.missing_odds,
        ]
        for fold in report.folds
    ]
    return _csv_text(_FOLD_COLUMNS, rows)


def _groups_csv(groups: Sequence[BacktestGroupSummary]) -> str:
    return _csv_text(_GROUP_COLUMNS, [_group_row(group) for group in groups])


def _calibration_csv(report: BacktestReport) -> str:
    ordered = sorted(
        report.reliability_points,
        key=lambda point: (
            _OUTCOME_ORDER.index(point.outcome)
            if point.outcome in _OUTCOME_ORDER
            else len(_OUTCOME_ORDER),
            point.bin_lower,
        ),
    )
    rows = [
        [
            point.outcome,
            f"{point.bin_lower:.6f}",
            f"{point.bin_upper:.6f}",
            point.count,
            f"{point.mean_predicted:.8f}",
            f"{point.observed_rate:.8f}",
        ]
        for point in ordered
    ]
    return _csv_text(_CALIBRATION_COLUMNS, rows)


def _summary_row(summary: BettingSummary) -> list[object]:
    return [
        summary.matches,
        summary.matches_with_odds,
        summary.missing_odds,
        summary.bets,
        summary.wins,
        _fmt(summary.hit_rate, 8),
        f"{summary.total_staked:.8f}",
        f"{summary.profit:.8f}",
        _fmt(summary.roi, 8),
        _fmt(summary.average_odds, 8),
        _fmt(summary.average_margin, 8),
        _fmt(summary.average_ev_offered, 8),
        _fmt(summary.average_ev_fair, 8),
        f"{summary.fair_profit:.8f}",
        _fmt(summary.fair_roi, 8),
        f"{summary.max_drawdown:.8f}",
        summary.longest_losing_run,
    ]


def _betting_groups_csv(groups: Sequence[BacktestBettingGroup]) -> str:
    rows = [[group.key, *_summary_row(group.summary)] for group in groups]
    return _csv_text(_BETTING_COLUMNS, rows)


def _sensitivity_csv(report: BacktestReport, *, kind: str) -> str:
    rows: list[list[object]] = []
    if kind == "threshold":
        for threshold_item in report.threshold_sensitivity:
            rows.append([f"{threshold_item.threshold:.6f}", *_summary_row(threshold_item.summary)])
    else:
        for margin_item in report.margin_sensitivity:
            rows.append([f"{margin_item.margin:.6f}", *_summary_row(margin_item.summary)])
    return _csv_text(_SENSITIVITY_COLUMNS, rows)


def _bets_csv(report: BacktestReport) -> str:
    rows = [_bet_row(bet) for bet in report.bets]
    return _csv_text(_BET_COLUMNS, rows)


def _bet_row(bet: BacktestBet) -> list[object]:
    return [
        bet.policy,
        _fmt(bet.threshold, 6),
        bet.match_id,
        bet.fixture_date.isoformat(),
        bet.league_code,
        bet.season,
        bet.home_team,
        bet.away_team,
        bet.predicted_outcome.value,
        f"{bet.predicted_probability:.8f}",
        f"{bet.odds:.8f}",
        f"{bet.fair_odds:.8f}",
        f"{bet.margin:.8f}",
        f"{bet.ev_offered:.8f}",
        f"{bet.ev_fair:.8f}",
        "true" if bet.won else "false",
        f"{bet.profit:.8f}",
        f"{bet.fair_profit:.8f}",
        bet.confidence_tier.value,
    ]


def _render_markdown(report: BacktestReport) -> str:
    lines: list[str] = [
        "# Backtest report",
        "",
        f"- Generated: {report.generated_at.isoformat()}",
        f"- Model: run={report.model_run_id}, kind={report.model_kind}, "
        f"calibration={report.model_calibration}, git={report.model_git_sha}",
        f"- Features ({len(report.feature_names)}): {', '.join(report.feature_names)}",
        f"- Policy selection: {report.policy}",
        f"- Primary value threshold θ: {report.value_threshold:g}",
        f"- Threshold sensitivity grid: "
        f"{', '.join(f'{value:g}' for value in report.threshold_grid)}",
        f"- Margin sensitivity grid: {', '.join(f'{value:g}' for value in report.margin_grid)}",
        f"- Evaluated leagues: {', '.join(report.league_codes)}",
        f"- Evaluated seasons: {', '.join(report.season_labels)}",
        (
            "- Phase 3 reproducibility: checked — reconstructed fold/pooled metrics "
            "match the saved model run"
            if report.reproduction_checked
            else "- Phase 3 reproducibility: not checked — league filter changes "
            "evaluated rows relative to saved fold metrics"
        ),
        "- LLM context: excluded from historical simulation (no historical news "
        "archive); predictions use calibrated base model probabilities only.",
        "- Decision-support analysis only; no bets were placed.",
        "",
        "## Policy A — model vs results",
        "",
        f"- Matches evaluated: {report.pooled.matches}",
        f"- Log loss: {report.pooled.log_loss:.5f}",
        f"- Brier score: {report.pooled.brier:.5f}",
        f"- Accuracy: {report.pooled.accuracy:.4f}",
        f"- Expected calibration error (10 bins): {report.expected_calibration_error:.5f}",
        f"- Missing-odds matches: {report.pooled.missing_odds}",
        f"- Average bookmaker margin (complete odds): {_pct(report.pooled.average_margin)}",
        "",
        "### Folds",
        "",
        "| Fold | Test season | Train | Test | Log loss | Brier | Accuracy | Missing odds |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fold in report.folds:
        lines.append(
            f"| {fold.fold} | {fold.test_season} | {fold.train_matches} | "
            f"{fold.matches} | {fold.log_loss:.5f} | {fold.brier:.5f} | "
            f"{fold.accuracy:.4f} | {fold.missing_odds} |"
        )
    _append_group_table(lines, "Per league", report.leagues)
    _append_group_table(lines, "Per season", report.seasons)
    _append_group_table(lines, "Per confidence tier", report.tiers)

    if report.all_pooled is not None:
        lines.extend(
            [
                "",
                "## Policy all — 1-unit flat stake on the predicted outcome",
                "",
                "Offered odds already include the bookmaker margin; fair odds remove it "
                "for comparison. Missing-odds matches are skipped and counted.",
                "",
                _summary_line("Pooled", report.all_pooled),
                "",
                "### By league",
                "",
            ]
        )
        _append_betting_table(lines, report.all_leagues)

    if report.value_pooled is not None:
        lines.extend(
            [
                "",
                f"## Policy value — EV > θ ({report.value_threshold:g})",
                "",
                "One best-EV side per match with complete odds; placed only when "
                "offered EV strictly exceeds θ. ROI uses offered odds (net of the "
                "bookmaker's margin); fair columns remove the margin for comparison.",
                "",
                _summary_line("Pooled", report.value_pooled),
                "",
                "### Threshold sensitivity (pooled)",
                "",
                "| θ | Bets | Hit rate | Avg odds | ROI | Fair ROI | EV/bet | "
                "Max DD | Longest losing run |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for threshold_row in report.threshold_sensitivity:
            summary = threshold_row.summary
            lines.append(
                f"| {threshold_row.threshold:.2f} | {summary.bets} | "
                f"{_pct(summary.hit_rate)} | "
                f"{_fmt(summary.average_odds, 4) or 'n/a'} | {_pct(summary.roi)} | "
                f"{_pct(summary.fair_roi)} | "
                f"{_fmt(summary.average_ev_offered, 4) or 'n/a'} | "
                f"{summary.max_drawdown:.2f} | {summary.longest_losing_run} |"
            )
        lines.extend(
            [
                "",
                "### Hypothetical margin sensitivity (pooled, primary θ)",
                "",
                "Odds derived from each match's fair probabilities using an equal "
                "m/3 probability mark-up per side (exact overround m); shows how "
                "many predictions survive rising margin.",
                "",
                "| Margin | Bets | Hit rate | Avg odds | ROI | EV/bet | "
                "Max DD | Longest losing run |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for margin_row in report.margin_sensitivity:
            summary = margin_row.summary
            lines.append(
                f"| {_pct(margin_row.margin)} | {summary.bets} | "
                f"{_pct(summary.hit_rate)} | "
                f"{_fmt(summary.average_odds, 4) or 'n/a'} | {_pct(summary.roi)} | "
                f"{_fmt(summary.average_ev_offered, 4) or 'n/a'} | "
                f"{summary.max_drawdown:.2f} | {summary.longest_losing_run} |"
            )
        lines.extend(["", "### By league", ""])
        _append_betting_table(lines, report.value_leagues)
        lines.extend(["", "### By season", ""])
        _append_betting_table(lines, report.value_seasons)
        lines.extend(["", "### By confidence tier", ""])
        _append_betting_table(lines, report.value_tiers)

    lines.extend(
        [
            "",
            "## Reading these results",
            "",
            "Per-league and per-tier samples can be small; always read bet counts "
            "alongside ROI and EV. Positive ROI from a handful of high-odds wins is "
            "not evidence of edge. Genuine edge requires positive EV after offered "
            "odds on a meaningful number of out-of-sample bets, consistent across "
            "folds, and not carried by one league or a few lucky results. The expected "
            "first answer is negative after margin.",
            "",
        ]
    )
    return "\n".join(lines)


def _append_group_table(
    lines: list[str], heading: str, groups: Sequence[BacktestGroupSummary]
) -> None:
    lines.extend(
        [
            "",
            f"### {heading}",
            "",
            "| Key | Matches | Log loss | Brier | Accuracy | Missing odds | Avg margin |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group in groups:
        lines.append(
            f"| {group.key} | {group.matches} | {group.log_loss:.5f} | "
            f"{group.brier:.5f} | {group.accuracy:.4f} | {group.missing_odds} | "
            f"{_pct(group.average_margin)} |"
        )


def _summary_line(label: str, summary: BettingSummary) -> str:
    return (
        f"{label}: matches={summary.matches}, with_odds={summary.matches_with_odds}, "
        f"missing_odds={summary.missing_odds}, bets={summary.bets}, "
        f"hit_rate={_pct(summary.hit_rate)}, avg_odds="
        f"{_fmt(summary.average_odds, 4) or 'n/a'}, profit={summary.profit:.4f}, "
        f"ROI={_pct(summary.roi)}, fair_profit={summary.fair_profit:.4f}, "
        f"fair_ROI={_pct(summary.fair_roi)}, EV/bet="
        f"{_fmt(summary.average_ev_offered, 4) or 'n/a'}, fair_EV/bet="
        f"{_fmt(summary.average_ev_fair, 4) or 'n/a'}, avg_margin="
        f"{_pct(summary.average_margin)}, max_drawdown={summary.max_drawdown:.4f}, "
        f"longest_losing_run={summary.longest_losing_run}."
    )


def _append_betting_table(lines: list[str], groups: Sequence[BacktestBettingGroup]) -> None:
    lines.extend(
        [
            "| Key | Matches | With odds | Missing | Bets | Hit rate | Avg odds | ROI | "
            "Avg margin | EV/bet | Fair EV/bet | Fair ROI | Profit | Max DD | Longest losing run |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    if not groups:
        lines.append(
            "| (none) | 0 | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 | 0 |"
        )
        return
    for group in groups:
        summary = group.summary
        lines.append(
            f"| {group.key} | {summary.matches} | {summary.matches_with_odds} | "
            f"{summary.missing_odds} | {summary.bets} | {_pct(summary.hit_rate)} | "
            f"{_fmt(summary.average_odds, 4) or 'n/a'} | {_pct(summary.roi)} | "
            f"{_pct(summary.average_margin)} | "
            f"{_fmt(summary.average_ev_offered, 4) or 'n/a'} | "
            f"{_fmt(summary.average_ev_fair, 4) or 'n/a'} | {_pct(summary.fair_roi)} | "
            f"{summary.profit:.2f} | {summary.max_drawdown:.2f} | "
            f"{summary.longest_losing_run} |"
        )


def _plot_reliability(path: Path, report: BacktestReport) -> None:
    points = report.reliability_points
    figure, axes = plt.subplots(figsize=(6.4, 6.4))
    try:
        axes.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            linestyle="--",
            color="0.5",
            label="Perfect calibration",
        )
        for outcome in _OUTCOME_ORDER:
            selected = sorted(
                (point for point in points if point.outcome == outcome),
                key=lambda point: point.mean_predicted,
            )
            if not selected:
                continue
            axes.plot(
                [point.mean_predicted for point in selected],
                [point.observed_rate for point in selected],
                marker="o",
                linewidth=1.8,
                label=_OUTCOME_LABELS.get(outcome, outcome),
            )
        axes.set_xlim(0.0, 1.0)
        axes.set_ylim(0.0, 1.0)
        axes.set_xlabel("Mean predicted probability")
        axes.set_ylabel("Observed frequency")
        axes.set_title(
            f"Backtest reliability ({report.model_run_id}, calibration={report.model_calibration})"
        )
        axes.grid(True, alpha=0.25)
        axes.legend(loc="upper left", frameon=False)
        _save_figure(figure, path)
    finally:
        plt.close(figure)


def _plot_roi_by_league(path: Path, report: BacktestReport) -> None:
    if report.value_pooled is not None:
        groups = report.value_leagues
        title = f"ROI by league — value policy (θ={report.value_threshold:g})"
    else:
        groups = report.all_leagues
        title = "ROI by league — all-predictions policy"
    figure, axes = plt.subplots(figsize=(8.0, 4.8))
    try:
        if not groups:
            axes.text(0.5, 0.5, "No evaluated leagues", ha="center", va="center")
            axes.set_axis_off()
        else:
            labels = [group.key for group in groups]
            rois = [
                (group.summary.roi * 100.0) if group.summary.roi is not None else 0.0
                for group in groups
            ]
            colors = ["#2a7f62" if value >= 0.0 else "#b23b3b" for value in rois]
            positions = list(range(len(groups)))
            axes.bar(positions, rois, color=colors)
            axes.set_xticks(positions)
            axes.set_xticklabels(labels)
            axes.axhline(0.0, color="0.3", linewidth=0.8)
            axes.set_ylabel("ROI (% of staked units)")
            axes.set_title(title)
            axes.grid(True, axis="y", alpha=0.25)
            span = max((abs(value) for value in rois), default=0.0)
            offset = max(span * 0.04, 1.0)
            for position, value, group in zip(positions, rois, groups, strict=True):
                y = value + (offset if value >= 0.0 else -offset)
                axes.text(
                    position,
                    y,
                    f"{value:+.1f}%\nn={group.summary.bets}",
                    ha="center",
                    va="bottom" if value >= 0.0 else "top",
                    fontsize=8,
                )
            lower = min(min(rois, default=0.0), 0.0) - span * 0.25 - offset
            upper = max(max(rois, default=0.0), 0.0) + span * 0.35 + offset
            axes.set_ylim(lower, upper)
        _save_figure(figure, path)
    finally:
        plt.close(figure)


def _plot_cumulative_pnl(path: Path, report: BacktestReport) -> None:
    figure, axes = plt.subplots(figsize=(8.0, 4.8))
    try:
        series: list[tuple[str, list[float]]] = []
        if report.all_pooled is not None:
            series.append(
                (
                    "all",
                    _cumulative([bet for bet in report.bets if bet.policy == "all"]),
                )
            )
        if report.value_pooled is not None:
            series.append(
                (
                    f"value θ={report.value_threshold:g}",
                    _cumulative([bet for bet in report.bets if bet.policy == "value"]),
                )
            )
        plotted = False
        for label, cumulative in series:
            if len(cumulative) <= 1:
                continue
            axes.plot(
                range(len(cumulative)),
                cumulative,
                linewidth=1.8,
                marker="o",
                markersize=3,
                label=label,
            )
            plotted = True
        if not plotted:
            axes.text(
                0.5,
                0.5,
                "No bets in selected policy/policies",
                ha="center",
                va="center",
            )
            axes.set_axis_off()
        else:
            axes.axhline(0.0, color="0.3", linewidth=0.8)
            axes.set_xlabel("Bet number (chronological)")
            axes.set_ylabel("Cumulative profit (1-unit flat stakes)")
            axes.set_title("Cumulative P&L — offered odds")
            axes.grid(True, alpha=0.25)
            axes.legend(loc="best", frameon=False)
        _save_figure(figure, path)
    finally:
        plt.close(figure)


def _cumulative(bets: Sequence[BacktestBet]) -> list[float]:
    cumulative = [0.0]
    running = 0.0
    for bet in bets:
        running += bet.profit
        cumulative.append(running)
    return cumulative


def _save_figure(figure: Any, path: Path) -> None:
    temp = path.with_name(path.name + ".part")
    figure.savefig(temp, format="png", dpi=150, bbox_inches="tight")
    temp.replace(path)
