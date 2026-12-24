"""Fixed confidence-tier rules and deterministic outcome picking (decision D-007).

These cutoffs are reporting conveniences frozen before the first prediction
sheet. They are deliberately constants, not settings or CLI options, so they
cannot be tuned per match after seeing output. Any future change needs a new
decision record and prospective evaluation.
"""

from enum import StrEnum

from match_engine.domain.models import Outcome, Probabilities

HIGH_TIER_MIN_PROBABILITY = 0.60
MEDIUM_TIER_MIN_PROBABILITY = 0.45


class ConfidenceTier(StrEnum):
    """How decisive the final (context-adjusted) top probability is."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


def assign_confidence_tier(probabilities: Probabilities) -> ConfidenceTier:
    """Classify final probabilities using the fixed D-007 thresholds."""
    top = max(probabilities.as_tuple())
    if top >= HIGH_TIER_MIN_PROBABILITY:
        return ConfidenceTier.HIGH
    if top >= MEDIUM_TIER_MIN_PROBABILITY:
        return ConfidenceTier.MEDIUM
    return ConfidenceTier.LOW


def predicted_outcome(probabilities: Probabilities) -> Outcome:
    """Return the most likely outcome, tie-breaking HOME > DRAW > AWAY."""
    best = Outcome.HOME
    best_probability = probabilities.home
    if probabilities.draw > best_probability:
        best = Outcome.DRAW
        best_probability = probabilities.draw
    if probabilities.away > best_probability:
        best = Outcome.AWAY
    return best
