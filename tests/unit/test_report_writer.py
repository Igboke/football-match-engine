"""Reliability report writer adapter: CSV ordering, PNG creation, atomic files."""

import csv
from pathlib import Path

from match_engine.adapters.reporting.reliability import FileReportWriter
from match_engine.application.dtos import ReliabilityPoint


def _point(
    outcome: str,
    lower: float,
    *,
    count: int = 3,
    mean_predicted: float = 0.25,
    observed_rate: float = 0.333333,
) -> ReliabilityPoint:
    return ReliabilityPoint(
        outcome=outcome,
        bin_lower=lower,
        bin_upper=lower + 0.1,
        count=count,
        mean_predicted=mean_predicted,
        observed_rate=observed_rate,
    )


def test_write_reliability_creates_sorted_csv_and_png(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    writer = FileReportWriter(reports_dir)
    points = [
        _point("away", 0.7, mean_predicted=0.75, observed_rate=0.8),
        _point("home", 0.3),
        _point("draw", 0.2, count=5),
        _point("home", 0.1, count=2, mean_predicted=0.15, observed_rate=0.0),
    ]

    csv_path, png_path = writer.write_reliability(points, calibration="sigmoid")

    assert csv_path == str(reports_dir / "reliability.csv")
    assert png_path == str(reports_dir / "reliability.png")
    assert sorted(path.name for path in reports_dir.iterdir()) == [
        "reliability.csv",
        "reliability.png",
    ]
    assert Path(png_path).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert Path(png_path).stat().st_size > 1000

    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == [
        "outcome",
        "bin_lower",
        "bin_upper",
        "count",
        "mean_predicted",
        "observed_rate",
    ]
    assert [row[0] for row in rows[1:]] == ["home", "home", "draw", "away"]
    assert [row[1] for row in rows[1:]] == [
        "0.100000",
        "0.300000",
        "0.200000",
        "0.700000",
    ]
    assert rows[1] == [
        "home",
        "0.100000",
        "0.200000",
        "2",
        "0.15000000",
        "0.00000000",
    ]
    assert rows[3] == [
        "draw",
        "0.200000",
        "0.300000",
        "5",
        "0.25000000",
        "0.33333300",
    ]


def test_write_reliability_handles_empty_points(tmp_path: Path) -> None:
    writer = FileReportWriter(tmp_path / "reports")

    csv_path, png_path = writer.write_reliability((), calibration="none")

    assert Path(csv_path).is_file()
    assert Path(csv_path).read_text(encoding="utf-8").count("\n") == 1
    assert Path(png_path).read_bytes().startswith(b"\x89PNG")
