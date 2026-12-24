"""Fixed confidence-tier boundaries and deterministic outcome selection (D-007)."""

import pytest

from match_engine.domain.models import Outcome, Probabilities
from match_engine.domain.tiers import (
    HIGH_TIER_MIN_PROBABILITY,
    MEDIUM_TIER_MIN_PROBABILITY,
    ConfidenceTier,
    assign_confidence_tier,
    predicted_outcome,
)


def _probs(home: float, draw: float) -> Probabilities:
    return Probabilities(home=home, draw=draw, away=1.0 - home - draw)


def test_tier_thresholds_are_fixed_constants() -> None:
    assert HIGH_TIER_MIN_PROBABILITY == 0.60
    assert MEDIUM_TIER_MIN_PROBABILITY == 0.45


def test_high_tier_edge_is_inclusive_at_060() -> None:
    assert assign_confidence_tier(_probs(0.60, 0.20)) is ConfidenceTier.HIGH
    assert assign_confidence_tier(_probs(0.5999, 0.20)) is ConfidenceTier.MEDIUM


def test_medium_tier_edge_is_inclusive_at_045() -> None:
    assert assign_confidence_tier(_probs(0.45, 0.30)) is ConfidenceTier.MEDIUM
    assert assign_confidence_tier(_probs(0.4499, 0.30)) is ConfidenceTier.LOW


def test_tier_uses_largest_probability_regardless_of_outcome() -> None:
    assert assign_confidence_tier(Probabilities(0.70, 0.20, 0.10)) is ConfidenceTier.HIGH
    assert assign_confidence_tier(Probabilities(0.10, 0.70, 0.20)) is ConfidenceTier.HIGH
    assert assign_confidence_tier(Probabilities(0.20, 0.10, 0.70)) is ConfidenceTier.HIGH
    assert assign_confidence_tier(Probabilities(0.50, 0.30, 0.20)) is ConfidenceTier.MEDIUM
    assert assign_confidence_tier(Probabilities(0.20, 0.50, 0.30)) is ConfidenceTier.MEDIUM
    assert assign_confidence_tier(Probabilities(0.20, 0.30, 0.50)) is ConfidenceTier.MEDIUM
    assert assign_confidence_tier(Probabilities(0.40, 0.35, 0.25)) is ConfidenceTier.LOW
    assert assign_confidence_tier(Probabilities(0.25, 0.40, 0.35)) is ConfidenceTier.LOW
    assert assign_confidence_tier(Probabilities(0.35, 0.25, 0.40)) is ConfidenceTier.LOW


def test_predicted_outcome_uses_canonical_tie_break_home_then_draw_then_away() -> None:
    assert predicted_outcome(_probs(0.35, 0.35)) is Outcome.HOME
    assert predicted_outcome(_probs(0.30, 0.35)) is Outcome.DRAW
    assert predicted_outcome(_probs(0.25, 0.25)) is Outcome.AWAY


def test_predicted_outcome_picks_unique_maximum() -> None:
    assert predicted_outcome(_probs(0.60, 0.20)) is Outcome.HOME
    assert predicted_outcome(_probs(0.20, 0.55)) is Outcome.DRAW
    assert predicted_outcome(_probs(0.20, 0.25)) is Outcome.AWAY


@pytest.mark.parametrize(
    "probabilities",
    [
        Probabilities(1 / 3, 1 / 3, 1 / 3),
        Probabilities(0.0, 0.0, 1.0),
        Probabilities(0.0, 1.0, 0.0),
    ],
)
def test_tiers_handle_valid_extreme_probabilities(probabilities: Probabilities) -> None:
    expected = (
        ConfidenceTier.LOW
        if abs(max(probabilities.as_tuple()) - 1 / 3) < 1e-9
        else ConfidenceTier.HIGH
    )
    assert assign_confidence_tier(probabilities) is expected
    assert isinstance(predicted_outcome(probabilities), Outcome)
