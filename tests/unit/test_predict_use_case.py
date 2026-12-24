"""Prediction pipeline use-case tests with offline fakes (decision D-007)."""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import pytest

from match_engine.application.dtos import (
    EloRun,
    MetricSummary,
    ModelRunMetadata,
    StoredModelRun,
)
from match_engine.application.errors import (
    DataNotIngestedError,
    FixtureInputError,
    ModelArtifactError,
    ModelNotTrainedError,
    RatingsNotComputedError,
    UnknownLeagueError,
)
from match_engine.application.use_cases.predict import (
    MissingEloPolicy,
    PredictConfig,
    PredictUseCase,
)
from match_engine.application.use_cases.research_context import (
    ContextFixtureResult,
    ResearchContextReport,
)
from match_engine.domain.context import adjust_probabilities, context_log_odds_shift
from match_engine.domain.features import FEATURE_NAMES, build_fixture_feature_row
from match_engine.domain.models import (
    ContextSignal,
    Fixture,
    Match,
    Odds,
    Outcome,
    make_match_id,
)
from match_engine.domain.models import Probabilities as DomainProbabilities
from match_engine.domain.prediction import Prediction
from match_engine.domain.tiers import ConfidenceTier

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
METRIC = MetricSummary(matches=2, log_loss=1.0, brier=0.6, accuracy=0.5)
DEFAULT_BASE = DomainProbabilities(0.5, 0.3, 0.2)

FIXTURE_A = Fixture(
    fixture_date=date(2026, 12, 26),
    league_code="E0",
    home_team="Arsenal",
    away_team="Chelsea",
)
FIXTURE_B = Fixture(
    fixture_date=date(2026, 12, 27),
    league_code="E0",
    home_team="Liverpool",
    away_team="Everton",
)
FIXTURE_SP1 = Fixture(
    fixture_date=date(2026, 12, 26),
    league_code="SP1",
    home_team="Real Madrid",
    away_team="Sevilla",
)


def _match(
    home: str,
    away: str,
    day: date,
    *,
    league: str = "E0",
    season: str = "2023/24",
    home_goals: int = 2,
    away_goals: int = 0,
) -> Match:
    return Match(
        match_id=make_match_id(league, season, day, home, away),
        league_code=league,
        season=season,
        match_date=day,
        home_team=home,
        away_team=away,
        home_goals=home_goals,
        away_goals=away_goals,
        odds=Odds(2.0, 3.4, 4.1),
        odds_source="B365",
    )


DEFAULT_MATCHES = (
    _match("Arsenal", "Chelsea", date(2026, 12, 20)),
    _match("Liverpool", "Everton", date(2026, 12, 21), home_goals=1, away_goals=1),
    # Same-day match must neither leak into features nor count as data_as_of.
    _match("Arsenal", "Liverpool", date(2026, 12, 26), home_goals=5, away_goals=0),
    _match("Real Madrid", "Sevilla", date(2026, 12, 20), league="SP1"),
)


def _signal(
    *,
    home_score: int = 0,
    away_score: int = 0,
    reasoning: str = "llm_unavailable",
    source: str = "null",
    model: str = "none",
    content_hash: str = "a" * 64,
) -> ContextSignal:
    return ContextSignal(
        home_score=home_score,
        away_score=away_score,
        reasoning=reasoning,
        source=source,
        model=model,
        created_at=NOW,
        content_hash=content_hash,
    )


def _metadata(
    *,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    run_id: str = "train-1",
) -> ModelRunMetadata:
    return ModelRunMetadata(
        run_id=run_id,
        computed_at=NOW,
        git_sha="abc123",
        config_hash="config-hash",
        seed=7,
        feature_names=feature_names,
        model_kind="multinomial",
        calibration="sigmoid",
        training_matches=8,
        training_seasons=("2022/23", "2023/24"),
        fold_count=1,
        selected_metrics=METRIC,
        selected_folds=(),
        experiments=(),
        feature_decisions=(),
        baseline_frequency=METRIC,
        always_home_accuracy=0.5,
        expected_calibration_error=0.01,
        reliability_csv="reports/reliability.csv",
        reliability_png="reports/reliability.png",
    )


def _stored(metadata: ModelRunMetadata | None = None) -> StoredModelRun:
    meta = metadata if metadata is not None else _metadata()
    return StoredModelRun(
        metadata=meta,
        artifact_dir=f"artifacts/{meta.run_id}",
        model_path=f"artifacts/{meta.run_id}/model.joblib",
    )


def _fixture_key(fixture: Fixture) -> tuple[date, str, str, str]:
    return (
        fixture.fixture_date,
        fixture.league_code,
        fixture.home_team,
        fixture.away_team,
    )


class FakeFixtures:
    def __init__(self, fixtures: tuple[Fixture, ...]) -> None:
        self.fixtures = fixtures
        self.calls = 0

    def load(self) -> tuple[Fixture, ...]:
        self.calls += 1
        return self.fixtures


class FakeMatches:
    def __init__(self, matches: tuple[Match, ...]) -> None:
        self.matches = matches
        self.calls = 0

    def all_matches(self) -> tuple[Match, ...]:
        self.calls += 1
        return self.matches


class FakeRatings:
    def __init__(
        self,
        ratings: dict[tuple[str, str], float | None] | None = None,
        *,
        has_run: bool = True,
    ) -> None:
        self.ratings = ratings or {}
        self.has_run = has_run
        self.latest_run_calls = 0
        self.rating_calls: list[tuple[str, str, date]] = []

    def latest_elo_run(self) -> EloRun | None:
        self.latest_run_calls += 1
        if not self.has_run:
            return None
        return EloRun(
            id=1,
            computed_at=NOW,
            config_json="{}",
            match_count=4,
            snapshot_count=8,
        )

    def rating_before(self, league_code: str, team: str, before: date) -> float | None:
        self.rating_calls.append((league_code, team, before))
        return self.ratings.get((league_code, team), 1600.0)


class FakeModel:
    def __init__(
        self,
        probabilities: DomainProbabilities | Any = DEFAULT_BASE,
        *,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
    ) -> None:
        self._feature_names = feature_names
        self._probabilities = probabilities
        self.calls: list[tuple[object, ...]] = []

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    def predict_proba(self, rows: Any) -> tuple[DomainProbabilities, ...]:
        captured = tuple(rows)
        self.calls.append(captured)
        if callable(self._probabilities):
            return tuple(self._probabilities(row, index) for index, row in enumerate(captured))
        if isinstance(self._probabilities, DomainProbabilities):
            return tuple(self._probabilities for _ in captured)
        return tuple(self._probabilities)


class FakeStore:
    def __init__(
        self,
        stored: StoredModelRun | None,
        model: object,
        *,
        load_error: Exception | None = None,
    ) -> None:
        self.stored = stored
        self.model = model
        self.load_error = load_error
        self.latest_calls = 0
        self.load_calls: list[str] = []

    def latest_run(self) -> StoredModelRun | None:
        self.latest_calls += 1
        return self.stored

    def load_model(self, run_id: str) -> object:
        self.load_calls.append(run_id)
        if self.load_error is not None:
            raise self.load_error
        return self.model


class FakeContext:
    def __init__(
        self,
        signals: dict[tuple[date, str, str, str], ContextSignal] | None = None,
        *,
        cache_hits: set[tuple[date, str, str, str]] | None = None,
    ) -> None:
        self.signals = signals or {}
        self.cache_hits = cache_hits or set()
        self.calls: list[tuple[Fixture, ...]] = []

    def run(self, fixtures: Any) -> ResearchContextReport:
        captured = tuple(fixtures)
        self.calls.append(captured)
        results: list[ContextFixtureResult] = []
        for fixture in captured:
            key = _fixture_key(fixture)
            signal = self.signals.get(key, _signal())
            results.append(
                ContextFixtureResult(
                    fixture=fixture,
                    home_news_count=0,
                    away_news_count=0,
                    signal=signal,
                    cache_hit=key in self.cache_hits,
                    log_odds_shift=context_log_odds_shift(signal),
                )
            )
        return ResearchContextReport(results=tuple(results))


class FakePredictions:
    def __init__(self) -> None:
        self.saved: list[tuple[Prediction, ...]] = []

    def save(self, predictions: Any) -> None:
        self.saved.append(tuple(predictions))


class FakeReports:
    def __init__(self) -> None:
        self.sheets: list[Any] = []

    def write(self, sheet: Any) -> tuple[str, str]:
        self.sheets.append(sheet)
        return ("reports/predictions.json", "reports/predictions.csv")


class FakeClock:
    def now(self) -> datetime:
        return NOW


class FakeLogger:
    def __init__(self) -> None:
        self.warnings: list[tuple[str, dict[str, object]]] = []

    def warning(self, event: str, **fields: object) -> None:
        self.warnings.append((event, fields))


@dataclass
class Harness:
    fixtures: FakeFixtures
    matches: FakeMatches
    ratings: FakeRatings
    model: Any
    store: FakeStore
    context: FakeContext
    predictions: FakePredictions
    reports: FakeReports
    logger: FakeLogger
    use_case: PredictUseCase

    def run(self, config: PredictConfig | None = None):
        return self.use_case.run(config)

    def prediction_for(self, report: Any, fixture: Fixture) -> Prediction:
        return next(
            prediction for prediction in report.sheet.predictions if prediction.fixture == fixture
        )


def _harness(
    *,
    fixtures: tuple[Fixture, ...] = (FIXTURE_A,),
    matches: tuple[Match, ...] = DEFAULT_MATCHES,
    ratings: dict[tuple[str, str], float | None] | None = None,
    has_ratings: bool = True,
    has_model: bool = True,
    metadata: ModelRunMetadata | None = None,
    model: object | None = None,
    load_error: Exception | None = None,
    context: FakeContext | None = None,
) -> Harness:
    fixture_source = FakeFixtures(fixtures)
    match_repo = FakeMatches(matches)
    rating_repo = FakeRatings(ratings, has_run=has_ratings)
    selected_metadata = metadata if metadata is not None else _metadata()
    selected_model = model if model is not None else FakeModel()
    stored = _stored(selected_metadata) if has_model else None
    store = FakeStore(stored, selected_model, load_error=load_error)
    context_stub = context if context is not None else FakeContext()
    predictions = FakePredictions()
    reports = FakeReports()
    logger = FakeLogger()
    use_case = PredictUseCase(
        fixtures=fixture_source,  # type: ignore[arg-type]
        matches=match_repo,  # type: ignore[arg-type]
        ratings=rating_repo,  # type: ignore[arg-type]
        models=store,  # type: ignore[arg-type]
        context=context_stub,  # type: ignore[arg-type]
        predictions=predictions,  # type: ignore[arg-type]
        reports=reports,  # type: ignore[arg-type]
        clock=FakeClock(),  # type: ignore[arg-type]
        logger=logger,
    )
    return Harness(
        fixtures=fixture_source,
        matches=match_repo,
        ratings=rating_repo,
        model=selected_model,
        store=store,
        context=context_stub,
        predictions=predictions,
        reports=reports,
        logger=logger,
        use_case=use_case,
    )


def test_predict_builds_as_of_features_applies_context_persists_and_writes_sheet() -> None:
    base = DomainProbabilities(0.50, 0.30, 0.20)
    signal = _signal(
        home_score=2,
        away_score=-1,
        reasoning="Home striker returns; away defender suspended.",
        source="gemini",
        model="gemini-2.5-flash",
        content_hash="b" * 64,
    )
    context = FakeContext(
        signals={_fixture_key(FIXTURE_A): signal},
        cache_hits={_fixture_key(FIXTURE_A)},
    )
    harness = _harness(model=FakeModel(base), context=context)

    report = harness.run()

    prediction = harness.prediction_for(report, FIXTURE_A)
    expected_final = adjust_probabilities(base, signal)
    assert prediction.base_probabilities == base
    assert prediction.final_probabilities == expected_final
    assert prediction.final_probabilities.as_tuple() == pytest.approx(expected_final.as_tuple())
    assert sum(prediction.final_probabilities.as_tuple()) == pytest.approx(1.0)
    assert prediction.predicted_outcome is Outcome.HOME
    assert prediction.confidence_tier is ConfidenceTier.MEDIUM
    assert prediction.rank == 1
    assert prediction.context_signal == signal
    assert prediction.context_cache_hit is True
    assert prediction.log_odds_shift == pytest.approx(0.24)
    assert prediction.provisional is False
    assert prediction.provisional_reasons == ()
    assert prediction.data_as_of == date(2026, 12, 21)
    assert prediction.what_would_change_this == (
        "Home striker returns; away defender suspended. "
        "[context: gemini/gemini-2.5-flash, scored 2026-12-24T12:00:00+00:00; "
        "results data as of 2026-12-21]"
    )
    assert prediction.model_run_id == "train-1"
    assert prediction.model_git_sha == "abc123"
    assert prediction.predicted_at == NOW

    assert len(harness.model.calls) == 1
    feature_rows = harness.model.calls[0]
    assert len(feature_rows) == 1
    expected_row = build_fixture_feature_row(
        DEFAULT_MATCHES,
        FIXTURE_A,
        home_rating=1600.0,
        away_rating=1600.0,
    )
    assert feature_rows[0].features == expected_row.features
    assert len(feature_rows[0].features) == len(FEATURE_NAMES)

    assert harness.ratings.rating_calls == [
        ("E0", "Arsenal", date(2026, 12, 26)),
        ("E0", "Chelsea", date(2026, 12, 26)),
    ]
    assert harness.context.calls == [(FIXTURE_A,)]
    assert harness.predictions.saved == [(prediction,)]
    assert harness.reports.sheets == [report.sheet]
    assert report.json_path == "reports/predictions.json"
    assert report.csv_path == "reports/predictions.csv"

    sheet = report.sheet
    assert sheet.generated_at == NOW
    assert sheet.model_run_id == "train-1"
    assert sheet.model_kind == "multinomial"
    assert sheet.model_calibration == "sigmoid"
    assert sheet.model_git_sha == "abc123"
    assert sheet.tier_high_min == 0.60
    assert sheet.tier_medium_min == 0.45
    assert sheet.log_odds_per_point == 0.08
    assert sheet.max_log_odds_shift == 0.30
    assert sheet.predictions == (prediction,)
    assert sheet.skipped == ()
    assert harness.logger.warnings == []


def test_neutral_context_keeps_base_exactly_and_extreme_score_hits_shift_cap() -> None:
    base = DomainProbabilities(0.50, 0.30, 0.20)
    extreme = _signal(
        home_score=3,
        away_score=-3,
        reasoning="Extreme swing.",
        source="gemini",
        model="gemini-2.5-flash",
    )
    context = FakeContext(signals={_fixture_key(FIXTURE_B): extreme})
    model = FakeModel(lambda row, index: base)  # type: ignore[arg-type]
    harness = _harness(
        fixtures=(FIXTURE_A, FIXTURE_B),
        model=model,
        context=context,
    )

    report = harness.run()

    neutral = harness.prediction_for(report, FIXTURE_A)
    adjusted = harness.prediction_for(report, FIXTURE_B)
    assert neutral.final_probabilities == neutral.base_probabilities
    assert neutral.log_odds_shift == 0.0
    assert adjusted.log_odds_shift == 0.30
    assert adjusted.final_probabilities == adjust_probabilities(base, extreme)
    assert adjusted.final_probabilities != adjusted.base_probabilities
    assert sum(adjusted.final_probabilities.as_tuple()) == pytest.approx(1.0)
    assert adjusted.what_would_change_this == (
        "Extreme swing. [context: gemini/gemini-2.5-flash, "
        "scored 2026-12-24T12:00:00+00:00; results data as of 2026-12-26]"
    )
    assert len(harness.predictions.saved) == 1
    assert len(harness.predictions.saved[0]) == 2


def test_ranking_sorts_by_descending_top_probability_then_deterministic_ties() -> None:
    fixtures = (
        Fixture(
            fixture_date=date(2026, 12, 27),
            league_code="E0",
            home_team="Arsenal",
            away_team="Chelsea",
        ),
        Fixture(
            fixture_date=date(2026, 12, 26),
            league_code="SP1",
            home_team="Arsenal",
            away_team="Chelsea",
        ),
        Fixture(
            fixture_date=date(2026, 12, 26),
            league_code="E0",
            home_team="Chelsea",
            away_team="Arsenal",
        ),
        Fixture(
            fixture_date=date(2026, 12, 26),
            league_code="E0",
            home_team="Arsenal",
            away_team="Chelsea",
        ),
        Fixture(
            fixture_date=date(2026, 12, 26),
            league_code="E0",
            home_team="Arsenal",
            away_team="Aston Villa",
        ),
    )
    harness = _harness(fixtures=fixtures, model=FakeModel(DomainProbabilities(0.5, 0.3, 0.2)))

    report = harness.run()

    expected_dates = [date(2026, 12, 26)] * 4 + [date(2026, 12, 27)]
    ordered = list(report.sheet.predictions)
    assert [item.rank for item in ordered] == [1, 2, 3, 4, 5]
    assert [item.fixture.fixture_date for item in ordered] == expected_dates
    assert [item.fixture.league_code for item in ordered[:4]] == ["E0", "E0", "E0", "SP1"]
    assert [item.fixture.home_team for item in ordered[:3]] == [
        "Arsenal",
        "Arsenal",
        "Chelsea",
    ]
    assert [item.fixture.away_team for item in ordered[:2]] == ["Aston Villa", "Chelsea"]
    assert [item.fixture for item in ordered] == [
        fixtures[4],
        fixtures[3],
        fixtures[2],
        fixtures[1],
        fixtures[0],
    ]
    assert harness.predictions.saved == [tuple(ordered)]


def test_duplicate_fixture_rows_are_predicted_and_persisted_individually() -> None:
    harness = _harness(fixtures=(FIXTURE_A, FIXTURE_A))

    report = harness.run()

    assert len(report.sheet.predictions) == 2
    assert [item.rank for item in report.sheet.predictions] == [1, 2]
    assert [item.fixture for item in report.sheet.predictions] == [FIXTURE_A, FIXTURE_A]
    assert harness.context.calls == [(FIXTURE_A, FIXTURE_A)]
    assert len(harness.predictions.saved[0]) == 2


def test_missing_elo_provisional_uses_1500_flags_reasons_and_warns() -> None:
    ratings = {
        ("E0", "Arsenal"): None,
        ("E0", "Chelsea"): 1700.0,
        ("E0", "Liverpool"): None,
        ("E0", "Everton"): None,
    }
    context = FakeContext()
    harness = _harness(
        fixtures=(FIXTURE_A, FIXTURE_B),
        ratings=ratings,
        context=context,
    )

    report = harness.run()

    first = harness.prediction_for(report, FIXTURE_A)
    second = harness.prediction_for(report, FIXTURE_B)
    assert first.provisional is True
    assert first.provisional_reasons == ("missing_home_elo",)
    assert second.provisional is True
    assert second.provisional_reasons == ("missing_home_elo", "missing_away_elo")
    assert first.what_would_change_this.endswith(" [provisional: missing_home_elo]")
    assert second.what_would_change_this.endswith(
        " [provisional: missing_home_elo, missing_away_elo]"
    )

    rows = harness.model.calls[0]
    assert rows[0].features[0] == pytest.approx(-200.0)
    assert rows[1].features[0] == pytest.approx(0.0)
    assert len(context.calls) == 1
    assert len(context.calls[0]) == 2
    assert [event for event, _ in harness.logger.warnings] == [
        "predict_fixture_provisional_missing_elo",
        "predict_fixture_provisional_missing_elo",
    ]
    assert harness.logger.warnings[0][1]["home_team"] == "Arsenal"
    assert harness.logger.warnings[0][1]["reasons"] == ["missing_home_elo"]
    assert harness.logger.warnings[0][1]["rating"] == 1500.0
    assert len(harness.predictions.saved[0]) == 2


def test_missing_elo_skip_omits_fixture_before_model_context_and_persistence() -> None:
    ratings = {
        ("E0", "Arsenal"): None,
        ("E0", "Chelsea"): 1700.0,
        ("E0", "Liverpool"): 1600.0,
        ("E0", "Everton"): 1600.0,
    }
    harness = _harness(fixtures=(FIXTURE_A, FIXTURE_B), ratings=ratings)

    report = harness.run(PredictConfig(missing_elo=MissingEloPolicy.SKIP))

    assert [item.fixture for item in report.sheet.predictions] == [FIXTURE_B]
    assert len(report.sheet.skipped) == 1
    skipped = report.sheet.skipped[0]
    assert skipped.fixture == FIXTURE_A
    assert skipped.reason == "missing_home_elo"
    assert harness.model.calls == [tuple(harness.model.calls[0])]
    assert len(harness.model.calls[0]) == 1
    assert (
        harness.model.calls[0][0].features
        == build_fixture_feature_row(
            DEFAULT_MATCHES,
            FIXTURE_B,
            home_rating=1600.0,
            away_rating=1600.0,
        ).features
    )
    assert harness.context.calls == [(FIXTURE_B,)]
    assert len(harness.predictions.saved) == 1
    assert [item.fixture for item in harness.predictions.saved[0]] == [FIXTURE_B]
    assert len(harness.logger.warnings) == 1
    event, fields = harness.logger.warnings[0]
    assert event == "predict_fixture_skipped_missing_elo"
    assert fields["league_code"] == "E0"
    assert fields["home_team"] == "Arsenal"
    assert fields["reasons"] == ["missing_home_elo"]


def test_all_fixtures_skipped_writes_empty_sheet_without_persisting_or_context_calls() -> None:
    ratings = {
        ("E0", "Arsenal"): None,
        ("E0", "Chelsea"): 1700.0,
    }
    harness = _harness(fixtures=(FIXTURE_A,), ratings=ratings)

    report = harness.run(PredictConfig(missing_elo=MissingEloPolicy.SKIP))

    assert report.sheet.predictions == ()
    assert [item.fixture for item in report.sheet.skipped] == [FIXTURE_A]
    assert harness.model.calls == []
    assert harness.context.calls == []
    assert harness.predictions.saved == []
    assert harness.reports.sheets == [report.sheet]


def test_empty_fixture_list_fails_before_model_or_storage_work() -> None:
    harness = _harness(fixtures=())

    with pytest.raises(FixtureInputError, match="fixture list is empty"):
        harness.run()

    assert harness.fixtures.calls == 1
    assert harness.store.latest_calls == 0
    assert harness.store.load_calls == []
    assert harness.matches.calls == 0
    assert harness.ratings.latest_run_calls == 0
    assert harness.context.calls == []
    assert harness.ratings.rating_calls == []
    assert harness.predictions.saved == []
    assert harness.reports.sheets == []


def test_no_trained_model_raises_actionable_error_before_data_or_ratings() -> None:
    harness = _harness(has_model=False)

    with pytest.raises(ModelNotTrainedError, match="match-engine train"):
        harness.run()

    assert harness.store.latest_calls == 1
    assert harness.store.load_calls == []
    assert harness.matches.calls == 0
    assert harness.ratings.latest_run_calls == 0
    assert harness.context.calls == []
    assert harness.reports.sheets == []


def test_unreadable_model_artifact_is_wrapped_as_model_artifact_error() -> None:
    harness = _harness(load_error=OSError("missing model.joblib"))

    with pytest.raises(ModelArtifactError, match="could not load model artifact") as excinfo:
        harness.run()

    assert "train-1" in str(excinfo.value)
    assert harness.matches.calls == 0
    assert harness.ratings.latest_run_calls == 0
    assert harness.context.calls == []


def test_model_feature_list_mismatch_with_metadata_is_rejected() -> None:
    model = FakeModel(feature_names=("elo_diff",))
    harness = _harness(model=model)

    with pytest.raises(ModelArtifactError, match="has features"):
        harness.run()

    assert harness.matches.calls == 0
    assert harness.ratings.latest_run_calls == 0
    assert harness.context.calls == []


def test_empty_match_database_raises_data_not_ingested_before_ratings() -> None:
    harness = _harness(matches=())

    with pytest.raises(DataNotIngestedError, match="match-engine ingest"):
        harness.run()

    assert harness.store.load_calls == ["train-1"]
    assert harness.matches.calls == 1
    assert harness.ratings.latest_run_calls == 0
    assert harness.context.calls == []
    assert harness.reports.sheets == []


def test_unknown_fixture_league_lists_known_codes_before_ratings_or_context() -> None:
    unknown = Fixture(
        fixture_date=date(2026, 12, 26),
        league_code="XX",
        home_team="Arsenal",
        away_team="Chelsea",
    )
    harness = _harness(fixtures=(FIXTURE_A, unknown))

    with pytest.raises(UnknownLeagueError) as excinfo:
        harness.run()

    message = str(excinfo.value)
    assert "unknown league code 'XX'" in message
    assert "2026-12-26 XX Arsenal vs Chelsea" in message
    assert "E0" in message and "SP1" in message
    assert harness.ratings.latest_run_calls == 0
    assert harness.ratings.rating_calls == []
    assert harness.context.calls == []
    assert harness.reports.sheets == []


def test_missing_elo_run_raises_ratings_not_computed_before_context() -> None:
    harness = _harness(has_ratings=False)

    with pytest.raises(RatingsNotComputedError, match="match-engine ratings"):
        harness.run()

    assert harness.matches.calls == 1
    assert harness.ratings.latest_run_calls == 1
    assert harness.ratings.rating_calls == []
    assert harness.context.calls == []
    assert harness.predictions.saved == []
    assert harness.reports.sheets == []


def test_model_probability_count_mismatch_is_rejected_before_context() -> None:
    class WrongCountModel:
        feature_names = FEATURE_NAMES

        def predict_proba(self, rows: Any) -> tuple[DomainProbabilities, ...]:
            return ()

    harness = _harness(model=WrongCountModel())

    with pytest.raises(ModelArtifactError, match="model returned 0 probabilities for 1 fixtures"):
        harness.run()

    assert harness.context.calls == []
    assert harness.predictions.saved == []
    assert harness.reports.sheets == []


def test_unknown_missing_elo_policy_value_cannot_be_constructed_silently() -> None:
    with pytest.raises(ValueError):
        MissingEloPolicy("guess")
