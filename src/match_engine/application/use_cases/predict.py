"""Prediction pipeline: Elo features + calibrated model + bounded context.

Phase 5 (decision D-007) integrates the existing components without adding a
new model: load fixtures, validate prerequisites before any news/LLM work,
build leak-free as-of features from earlier matches, predict base
probabilities, reuse the cached research context layer, apply the bounded
log-odds adjustment, assign fixed confidence tiers, rank, persist every row,
and write the JSON/CSV decision-support sheet.
"""

from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum

from match_engine.application.dtos import PredictionSheet, SkippedFixture
from match_engine.application.errors import (
    DataNotIngestedError,
    FixtureInputError,
    ModelArtifactError,
    ModelNotTrainedError,
    RatingsNotComputedError,
    UnknownLeagueError,
)
from match_engine.application.ports import (
    Clock,
    FixtureSource,
    MatchRepository,
    ModelStore,
    OperationalLogger,
    PredictionReportWriter,
    PredictionRepository,
    RatingsRepository,
    TrainedModel,
)
from match_engine.application.use_cases.research_context import (
    ContextFixtureResult,
    ResearchContextUseCase,
)
from match_engine.domain.context import (
    DEFAULT_CONTEXT_ADJUSTMENT,
    adjust_probabilities,
    context_log_odds_shift,
)
from match_engine.domain.elo import EloConfig
from match_engine.domain.features import FixtureFeatureRow, build_fixture_feature_row
from match_engine.domain.models import ContextSignal, Fixture, Probabilities
from match_engine.domain.prediction import Prediction
from match_engine.domain.tiers import (
    HIGH_TIER_MIN_PROBABILITY,
    MEDIUM_TIER_MIN_PROBABILITY,
    assign_confidence_tier,
    predicted_outcome,
)

_INITIAL_ELO = EloConfig().initial_rating


class MissingEloPolicy(StrEnum):
    """How fixtures lacking a stored rating for either side are handled."""

    PROVISIONAL = "provisional"
    SKIP = "skip"


@dataclass(frozen=True, slots=True)
class PredictConfig:
    """Per-run prediction policy (fixed defaults are decision D-007)."""

    missing_elo: MissingEloPolicy = MissingEloPolicy.PROVISIONAL


@dataclass(frozen=True, slots=True)
class PredictReport:
    """Prediction sheet plus the paths of the written JSON/CSV reports."""

    sheet: PredictionSheet
    json_path: str
    csv_path: str


@dataclass(frozen=True, slots=True)
class _ResolvedFixture:
    fixture: Fixture
    feature_row: FixtureFeatureRow
    provisional_reasons: tuple[str, ...]


class PredictUseCase:
    """Turn an upcoming fixture list into a ranked, persisted prediction sheet."""

    def __init__(
        self,
        *,
        fixtures: FixtureSource,
        matches: MatchRepository,
        ratings: RatingsRepository,
        models: ModelStore,
        context: ResearchContextUseCase,
        predictions: PredictionRepository,
        reports: PredictionReportWriter,
        clock: Clock,
        logger: OperationalLogger,
    ) -> None:
        self._fixtures = fixtures
        self._matches = matches
        self._ratings = ratings
        self._models = models
        self._context = context
        self._predictions = predictions
        self._reports = reports
        self._clock = clock
        self._logger = logger

    def run(self, config: PredictConfig | None = None) -> PredictReport:
        """Score, rank, persist, and report every eligible fixture."""
        cfg = config if config is not None else PredictConfig()
        fixtures = self._fixtures.load()
        if not fixtures:
            raise FixtureInputError(
                "fixture list is empty; provide at least one fixture with "
                "date, league, home_team, away_team"
            )

        stored = self._models.latest_run()
        if stored is None:
            raise ModelNotTrainedError(
                "no trained model found; run 'match-engine train' before predict"
            )
        model = self._load_model(stored.metadata.run_id, stored.metadata.feature_names)

        matches = self._matches.all_matches()
        if not matches:
            raise DataNotIngestedError(
                "no matches stored; run 'match-engine ingest' before predict"
            )
        known_leagues = sorted({match.league_code for match in matches})
        known_set = set(known_leagues)
        for fixture in fixtures:
            if fixture.league_code not in known_set:
                raise UnknownLeagueError(
                    f"unknown league code {fixture.league_code!r} in fixture "
                    f"{_fixture_label(fixture)}; known league codes: "
                    f"{', '.join(known_leagues)}"
                )

        if self._ratings.latest_elo_run() is None:
            raise RatingsNotComputedError(
                "no Elo ratings stored; run 'match-engine ratings' before predict"
            )

        resolved: list[_ResolvedFixture] = []
        skipped: list[SkippedFixture] = []
        for fixture in fixtures:
            home_rating = self._ratings.rating_before(
                fixture.league_code, fixture.home_team, fixture.fixture_date
            )
            away_rating = self._ratings.rating_before(
                fixture.league_code, fixture.away_team, fixture.fixture_date
            )
            reasons: list[str] = []
            if home_rating is None:
                reasons.append("missing_home_elo")
                home_rating = _INITIAL_ELO
            if away_rating is None:
                reasons.append("missing_away_elo")
                away_rating = _INITIAL_ELO
            provisional_reasons = tuple(reasons)

            if provisional_reasons and cfg.missing_elo is MissingEloPolicy.SKIP:
                reason = ", ".join(provisional_reasons)
                skipped.append(SkippedFixture(fixture=fixture, reason=reason))
                self._logger.warning(
                    "predict_fixture_skipped_missing_elo",
                    fixture_date=fixture.fixture_date.isoformat(),
                    league_code=fixture.league_code,
                    home_team=fixture.home_team,
                    away_team=fixture.away_team,
                    reasons=list(provisional_reasons),
                )
                continue
            if provisional_reasons:
                self._logger.warning(
                    "predict_fixture_provisional_missing_elo",
                    fixture_date=fixture.fixture_date.isoformat(),
                    league_code=fixture.league_code,
                    home_team=fixture.home_team,
                    away_team=fixture.away_team,
                    rating=_INITIAL_ELO,
                    reasons=list(provisional_reasons),
                )
            feature_row = build_fixture_feature_row(
                matches,
                fixture,
                home_rating=home_rating,
                away_rating=away_rating,
            )
            resolved.append(
                _ResolvedFixture(
                    fixture=fixture,
                    feature_row=feature_row,
                    provisional_reasons=provisional_reasons,
                )
            )

        base_predictions = self._base_probabilities(model, resolved)
        context_results = self._research_context(resolved)
        predicted_at = self._clock.now()

        drafts: list[Prediction] = []
        for item, base, context_result in zip(
            resolved, base_predictions, context_results, strict=True
        ):
            signal = context_result.signal
            final = adjust_probabilities(base, signal, config=DEFAULT_CONTEXT_ADJUSTMENT)
            shift = context_log_odds_shift(signal, config=DEFAULT_CONTEXT_ADJUSTMENT)
            item_reasons = item.provisional_reasons
            drafts.append(
                Prediction(
                    fixture=item.fixture,
                    rank=1,
                    base_probabilities=base,
                    final_probabilities=final,
                    predicted_outcome=predicted_outcome(final),
                    confidence_tier=assign_confidence_tier(final),
                    context_signal=signal,
                    context_cache_hit=context_result.cache_hit,
                    log_odds_shift=shift,
                    provisional=bool(item_reasons),
                    provisional_reasons=item_reasons,
                    data_as_of=item.feature_row.data_as_of,
                    what_would_change_this=_what_would_change_this(
                        signal,
                        data_as_of=item.feature_row.data_as_of,
                        provisional_reasons=item_reasons,
                    ),
                    model_run_id=stored.metadata.run_id,
                    model_git_sha=stored.metadata.git_sha,
                    predicted_at=predicted_at,
                )
            )

        ranked = _rank_predictions(drafts)
        if ranked:
            self._predictions.save(ranked)
        sheet = PredictionSheet(
            generated_at=predicted_at,
            model_run_id=stored.metadata.run_id,
            model_kind=stored.metadata.model_kind,
            model_calibration=stored.metadata.calibration,
            model_git_sha=stored.metadata.git_sha,
            tier_high_min=HIGH_TIER_MIN_PROBABILITY,
            tier_medium_min=MEDIUM_TIER_MIN_PROBABILITY,
            log_odds_per_point=DEFAULT_CONTEXT_ADJUSTMENT.log_odds_per_point,
            max_log_odds_shift=DEFAULT_CONTEXT_ADJUSTMENT.max_log_odds_shift,
            predictions=ranked,
            skipped=tuple(skipped),
        )
        json_path, csv_path = self._reports.write(sheet)
        return PredictReport(sheet=sheet, json_path=json_path, csv_path=csv_path)

    def _load_model(self, run_id: str, feature_names: tuple[str, ...]) -> TrainedModel:
        try:
            model = self._models.load_model(run_id)
        except Exception as exc:  # noqa: BLE001 - wrap any artifact read failure
            raise ModelArtifactError(
                f"could not load model artifact for run {run_id} "
                f"({exc}); retrain with 'match-engine train'"
            ) from exc
        if tuple(model.feature_names) != tuple(feature_names):
            raise ModelArtifactError(
                f"model artifact for run {run_id} has features "
                f"{tuple(model.feature_names)!r}, expected {tuple(feature_names)!r}; "
                "retrain with 'match-engine train'"
            )
        return model

    def _base_probabilities(
        self, model: TrainedModel, resolved: list[_ResolvedFixture]
    ) -> tuple[Probabilities, ...]:
        if not resolved:
            return ()
        predictions = tuple(model.predict_proba([item.feature_row for item in resolved]))
        if len(predictions) != len(resolved):
            raise ModelArtifactError(
                f"model returned {len(predictions)} probabilities for "
                f"{len(resolved)} fixtures; retrain with 'match-engine train'"
            )
        return predictions

    def _research_context(
        self, resolved: list[_ResolvedFixture]
    ) -> tuple[ContextFixtureResult, ...]:
        if not resolved:
            return ()
        report = self._context.run([item.fixture for item in resolved])
        results = report.results
        if len(results) != len(resolved):
            raise RuntimeError(
                f"context research returned {len(results)} results for {len(resolved)} fixtures"
            )
        return results


def _rank_predictions(predictions: list[Prediction]) -> tuple[Prediction, ...]:
    ordered = sorted(
        predictions,
        key=lambda prediction: (
            -max(prediction.final_probabilities.as_tuple()),
            prediction.fixture.fixture_date,
            prediction.fixture.league_code,
            prediction.fixture.home_team,
            prediction.fixture.away_team,
        ),
    )
    return tuple(
        replace(prediction, rank=index) for index, prediction in enumerate(ordered, start=1)
    )


def _what_would_change_this(
    signal: ContextSignal,
    *,
    data_as_of: date | None,
    provisional_reasons: tuple[str, ...],
) -> str:
    freshness = data_as_of.isoformat() if data_as_of is not None else "none"
    text = (
        f"{signal.reasoning} [context: {signal.source}/{signal.model}, "
        f"scored {signal.created_at.isoformat()}; results data as of {freshness}]"
    )
    if provisional_reasons:
        text += f" [provisional: {', '.join(provisional_reasons)}]"
    return text


def _fixture_label(fixture: Fixture) -> str:
    return (
        f"{fixture.fixture_date.isoformat()} {fixture.league_code} "
        f"{fixture.home_team} vs {fixture.away_team}"
    )
