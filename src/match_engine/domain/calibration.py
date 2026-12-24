"""Pure probability metrics and reliability-bin helpers (decision D-004).

Kept in the domain layer with plain Python math so every definition is
inspectable and testable: multiclass Brier score, log loss, accuracy, fixed-bin
reliability curves, and expected calibration error.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from match_engine.domain.models import Outcome, Probabilities

_OUTCOMES: tuple[Outcome, ...] = (Outcome.HOME, Outcome.DRAW, Outcome.AWAY)


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """One non-empty fixed-width reliability bucket."""

    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_rate: float

    @property
    def gap(self) -> float:
        """Signed calibration gap: mean predicted minus observed frequency."""
        return self.mean_predicted - self.observed_rate


def brier_score(predictions: Sequence[Probabilities], outcomes: Sequence[Outcome]) -> float:
    """Mean multiclass Brier score: ``mean(sum_k (p_k - y_k)^2)``."""
    validated_predictions, validated_outcomes = _validated_pairs(predictions, outcomes)
    total = 0.0
    for predicted, actual in zip(validated_predictions, validated_outcomes, strict=True):
        total += sum(
            (predicted.probability(outcome) - (1.0 if actual is outcome else 0.0)) ** 2
            for outcome in _OUTCOMES
        )
    return total / len(validated_predictions)


def log_loss(
    predictions: Sequence[Probabilities],
    outcomes: Sequence[Outcome],
    *,
    epsilon: float = 1e-15,
) -> float:
    """Mean negative log-likelihood of the realized outcome."""
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must be in (0, 1)")
    validated_predictions, validated_outcomes = _validated_pairs(predictions, outcomes)
    total = 0.0
    for predicted, actual in zip(validated_predictions, validated_outcomes, strict=True):
        probability = max(predicted.probability(actual), epsilon)
        total -= math.log(probability)
    return total / len(validated_predictions)


def accuracy(predictions: Sequence[Probabilities], outcomes: Sequence[Outcome]) -> float:
    """Fraction of matches whose highest-probability class is the result."""
    validated_predictions, validated_outcomes = _validated_pairs(predictions, outcomes)
    correct = sum(
        1
        for predicted, actual in zip(validated_predictions, validated_outcomes, strict=True)
        if _argmax(predicted) is actual
    )
    return correct / len(validated_predictions)


def reliability_bins(
    predictions: Sequence[Probabilities],
    outcomes: Sequence[Outcome],
    *,
    n_bins: int = 10,
    outcome: Outcome | None = None,
) -> tuple[ReliabilityBin, ...]:
    """Bin predicted probabilities against observed one-vs-rest frequencies.

    With ``outcome=None`` all three classes are pooled (each match contributes
    three ``(p, indicator)`` pairs). With a specific ``outcome`` only that
    class's predicted probabilities are binned. Only non-empty bins are
    returned, in ascending probability order.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    validated_predictions, validated_outcomes = _validated_pairs(predictions, outcomes)
    counts = [0] * n_bins
    predicted_sums = [0.0] * n_bins
    observed_sums = [0.0] * n_bins
    classes = _OUTCOMES if outcome is None else (outcome,)
    for predicted, actual in zip(validated_predictions, validated_outcomes, strict=True):
        for cls in classes:
            probability = predicted.probability(cls)
            index = min(int(probability * n_bins), n_bins - 1)
            counts[index] += 1
            predicted_sums[index] += probability
            observed_sums[index] += 1.0 if actual is cls else 0.0

    bins: list[ReliabilityBin] = []
    for index, count in enumerate(counts):
        if count == 0:
            continue
        bins.append(
            ReliabilityBin(
                lower=index / n_bins,
                upper=(index + 1) / n_bins,
                count=count,
                mean_predicted=predicted_sums[index] / count,
                observed_rate=observed_sums[index] / count,
            )
        )
    return tuple(bins)


def expected_calibration_error(
    predictions: Sequence[Probabilities],
    outcomes: Sequence[Outcome],
    *,
    n_bins: int = 10,
) -> float:
    """Count-weighted mean absolute gap across pooled reliability bins."""
    validated_predictions, validated_outcomes = _validated_pairs(predictions, outcomes)
    bins = reliability_bins(validated_predictions, validated_outcomes, n_bins=n_bins)
    weighted_gap = sum(item.count * abs(item.gap) for item in bins)
    return weighted_gap / (len(validated_predictions) * len(_OUTCOMES))


def _validated_pairs(
    predictions: Sequence[Probabilities], outcomes: Sequence[Outcome]
) -> tuple[Sequence[Probabilities], Sequence[Outcome]]:
    if len(predictions) != len(outcomes):
        raise ValueError(
            f"predictions and outcomes must have equal length "
            f"({len(predictions)} != {len(outcomes)})"
        )
    if not predictions:
        raise ValueError("at least one prediction is required")
    return predictions, outcomes


def _argmax(predicted: Probabilities) -> Outcome:
    # Deterministic tie-break: home, then draw, then away.
    best = Outcome.HOME
    best_value = predicted.home
    if predicted.draw > best_value:
        best = Outcome.DRAW
        best_value = predicted.draw
    if predicted.away > best_value:
        best = Outcome.AWAY
    return best
