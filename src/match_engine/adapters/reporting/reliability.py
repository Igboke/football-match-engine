"""Filesystem + matplotlib implementation of the ``ReportWriter`` port."""

import csv
import io
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from match_engine.application.dtos import ReliabilityPoint

_OUTCOME_ORDER: tuple[str, ...] = ("home", "draw", "away")
_OUTCOME_LABELS: dict[str, str] = {"home": "Home win", "draw": "Draw", "away": "Away win"}


class FileReportWriter:
    """Writes reliability CSV and PNG into ``reports_dir``."""

    def __init__(self, reports_dir: Path) -> None:
        self._reports_dir = reports_dir

    def write_reliability(
        self,
        points: Sequence[ReliabilityPoint],
        *,
        calibration: str,
    ) -> tuple[str, str]:
        self._reports_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self._reports_dir / "reliability.csv"
        png_path = self._reports_dir / "reliability.png"
        _write_csv(csv_path, points)
        _write_plot(png_path, points, calibration=calibration)
        return str(csv_path), str(png_path)


def _write_csv(path: Path, points: Sequence[ReliabilityPoint]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "outcome",
            "bin_lower",
            "bin_upper",
            "count",
            "mean_predicted",
            "observed_rate",
        ]
    )
    ordered = sorted(
        points,
        key=lambda point: (
            _OUTCOME_ORDER.index(point.outcome)
            if point.outcome in _OUTCOME_ORDER
            else len(_OUTCOME_ORDER),
            point.bin_lower,
        ),
    )
    for point in ordered:
        writer.writerow(
            [
                point.outcome,
                f"{point.bin_lower:.6f}",
                f"{point.bin_upper:.6f}",
                point.count,
                f"{point.mean_predicted:.8f}",
                f"{point.observed_rate:.8f}",
            ]
        )
    temp = path.with_name(path.name + ".part")
    temp.write_text(buffer.getvalue(), encoding="utf-8")
    temp.replace(path)


def _write_plot(path: Path, points: Sequence[ReliabilityPoint], *, calibration: str) -> None:
    figure, axes = plt.subplots(figsize=(6.4, 6.4))
    try:
        axes.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="0.5", label="Perfect calibration")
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
        axes.set_title(f"Reliability diagram (calibration={calibration})")
        axes.grid(True, alpha=0.25)
        axes.legend(loc="upper left", frameon=False)
        temp = path.with_name(path.name + ".part")
        figure.savefig(temp, format="png", dpi=150, bbox_inches="tight")
        temp.replace(path)
    finally:
        plt.close(figure)
