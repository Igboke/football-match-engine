"""Walk-forward season fold construction tests (no leakage across folds)."""

from datetime import date

from match_engine.domain.features import FEATURE_NAMES, FeatureRow
from match_engine.domain.models import Outcome
from match_engine.domain.validation import build_season_folds, season_chronology


def _row(
    match_id: str,
    season: str,
    match_date: date,
    *,
    league_code: str = "E0",
    outcome: Outcome = Outcome.HOME,
) -> FeatureRow:
    return FeatureRow(
        match_id=match_id,
        league_code=league_code,
        season=season,
        match_date=match_date,
        features=tuple(0.0 for _ in FEATURE_NAMES),
        outcome=outcome,
    )


def test_season_chronology_orders_by_first_fixture_date_then_label() -> None:
    rows = [
        _row("b1", "2024/25", date(2024, 8, 10)),
        _row("a1", "2023/24", date(2023, 8, 12)),
        _row("b0", "2024/25", date(2024, 8, 1)),
        _row("c1", "ZZ", date(2024, 8, 1)),
        _row("a2", "2023/24", date(2023, 9, 1)),
    ]

    assert season_chronology(rows) == ("2023/24", "2024/25", "ZZ")


def test_folds_train_on_earlier_seasons_and_never_overlap_test() -> None:
    rows = [
        _row("s3b", "2024/25", date(2024, 9, 2), league_code="SP1"),
        _row("s1a", "2022/23", date(2022, 8, 10)),
        _row("s2b", "2023/24", date(2023, 8, 20)),
        _row("s3a", "2024/25", date(2024, 8, 15)),
        _row("s1b", "2022/23", date(2022, 8, 15), league_code="SP1"),
        _row("s2a", "2023/24", date(2023, 8, 12)),
    ]

    folds = build_season_folds(rows)

    assert len(folds) == 2
    assert [fold.index for fold in folds] == [1, 2]
    assert folds[0].test_season == "2023/24"
    assert folds[0].train_seasons == ("2022/23",)
    assert folds[1].test_season == "2024/25"
    assert folds[1].train_seasons == ("2022/23", "2023/24")

    for fold in folds:
        train_seasons = {row.season for row in fold.train_rows}
        test_seasons = {row.season for row in fold.test_rows}
        assert train_seasons.isdisjoint(test_seasons)
        assert test_seasons == {fold.test_season}
        assert set(fold.train_seasons) == train_seasons
        assert train_seasons < set(fold.train_seasons) | test_seasons
        assert len(fold.train_rows) + len(fold.test_rows) <= len(rows)
        assert all(row.match_date <= date.fromisoformat("2024-08-15") for row in fold.train_rows)

    assert [row.match_id for row in folds[0].train_rows] == ["s1a", "s1b"]
    assert [row.match_id for row in folds[0].test_rows] == ["s2a", "s2b"]
    assert [row.match_id for row in folds[1].train_rows] == ["s1a", "s1b", "s2a", "s2b"]
    assert [row.match_id for row in folds[1].test_rows] == ["s3a", "s3b"]

    # Shuffled input produces identical folds and deterministic row order.
    assert build_season_folds(list(reversed(rows))) == folds


def test_first_season_is_warmup_only_and_empty_or_single_season_has_no_folds() -> None:
    single = [
        _row("a", "2023/24", date(2023, 8, 12)),
        _row("b", "2023/24", date(2023, 8, 19)),
    ]
    assert build_season_folds([]) == ()
    assert build_season_folds(single) == ()

    three = [
        _row("a", "S1", date(2021, 8, 1)),
        _row("b", "S2", date(2022, 8, 1)),
        _row("c", "S3", date(2023, 8, 1)),
    ]
    folds = build_season_folds(three)
    assert [fold.test_season for fold in folds] == ["S2", "S3"]
    assert all("S1" not in {row.season for row in fold.test_rows} for fold in folds)


def test_fold_test_rows_are_chronological_by_date_league_match_id() -> None:
    rows = [
        _row("z", "2024/25", date(2024, 8, 2), league_code="SP1"),
        _row("m", "2024/25", date(2024, 8, 2), league_code="E0"),
        _row("a", "2024/25", date(2024, 8, 2), league_code="E0"),
        _row("old", "2023/24", date(2023, 8, 1)),
    ]

    fold = build_season_folds(rows)[0]

    assert [row.match_id for row in fold.test_rows] == ["a", "m", "z"]
