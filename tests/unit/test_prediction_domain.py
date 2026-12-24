"""Domain prediction record invariants."""

from dataclasses import replace
from datetime import UTC, date, datetime

import pytest

from match_engine.domain.errors import InvalidPredictionError
from match_engine.domain.models import ContextSignal, Fixture, Outcome, Probabilities
from match_engine.domain.prediction import Prediction
from match_engine.domain.tiers import ConfidenceTier

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
FIXTURE = Fixture(
    fixture_date=date(2026, 12, 26),
    league_code="E0",
    home_team="Arsenal",
    away_team="Chelsea",
)
SIGNAL = ContextSignal(
    home_score=1,
    away_score=0,
    reasoning="Home striker returns to training.",
    source="gemini",
    model="gemini-2.5-flash",
    created_at=NOW,
    content_hash="a" * 64,
)


def _prediction(**overrides: object) -> Prediction:
    fields: dict[str, object] = {
        "fixture": FIXTURE,
        "rank": 1,
        "base_probabilities": Probabilities(0.5, 0.3, 0.2),
        "final_probabilities": Probabilities(0.55, 0.28, 0.17),
        "predicted_outcome": Outcome.HOME,
        "confidence_tier": ConfidenceTier.MEDIUM,
        "context_signal": SIGNAL,
        "context_cache_hit": False,
        "log_odds_shift": 0.08,
        "provisional": False,
        "provisional_reasons": (),
        "data_as_of": date(2026, 12, 20),
        "what_would_change_this": (
            "Home striker returns to training. [context: gemini/gemini-2.5-flash, "
            "scored 2026-12-24T12:00:00+00:00; results data as of 2026-12-20]"
        ),
        "model_run_id": "train-1",
        "model_git_sha": "abc123",
        "predicted_at": NOW,
    }
    fields.update(overrides)
    return Prediction(**fields)  # type: ignore[arg-type]


def test_valid_prediction_accepts_provenance_and_optional_fields() -> None:
    prediction = _prediction()

    assert prediction.rank == 1
    assert prediction.context_signal == SIGNAL
    assert prediction.provisional_reasons == ()
    assert prediction.data_as_of == date(2026, 12, 20)
    assert _prediction(data_as_of=None).data_as_of is None
    assert (
        _prediction(
            provisional=True,
            provisional_reasons=("missing_home_elo",),
        ).provisional
        is True
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rank": 0}, "rank"),
        ({"rank": True}, "rank"),
        ({"context_cache_hit": 1}, "context_cache_hit"),
        ({"log_odds_shift": float("nan")}, "log_odds_shift"),
        ({"provisional": True, "provisional_reasons": ()}, "provisional"),
        ({"provisional_reasons": (" ",)}, "provisional reasons"),
        ({"data_as_of": NOW}, "data_as_of"),
        ({"what_would_change_this": " "}, "what_would_change_this"),
        ({"model_run_id": ""}, "model_run_id"),
        ({"model_git_sha": " "}, "model_git_sha"),
        ({"predicted_at": datetime(2026, 12, 24, 12, 0)}, "predicted_at"),
    ],
)
def test_invalid_prediction_fields_raise(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(InvalidPredictionError, match=message):
        _prediction(**overrides)


def test_replace_keeps_prediction_immutable_and_valid() -> None:
    prediction = replace(_prediction(), rank=2)

    assert prediction.rank == 2
    assert prediction.fixture == FIXTURE
