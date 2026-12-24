"""Pure calibration and metric helper tests with hand-checked values."""

import math

import pytest

from match_engine.domain.calibration import (
    accuracy,
    brier_score,
    expected_calibration_error,
    log_loss,
    reliability_bins,
)
from match_engine.domain.errors import InvalidProbabilityError
from match_engine.domain.models import Outcome, Probabilities

H = Outcome.HOME
D = Outcome.DRAW
A = Outcome.AWAY


def test_probabilities_validate_shape_and_normalization() -> None:
    probs = Probabilities(0.5, 0.3, 0.2)
    assert probs.as_tuple() == (0.5, 0.3, 0.2)
    assert probs.probability(H) == 0.5
    assert probs.probability(D) == 0.3
    assert probs.probability(A) == 0.2
    assert Probabilities(1 / 3, 1 / 3, 1 / 3).as_tuple() == pytest.approx((1 / 3,) * 3)

    for values in (
        (-0.1, 0.6, 0.5),
        (1.1, -0.1, 0.0),
        (0.5, 0.5, 0.5),
        (0.2, 0.2, 0.2),
        (math.nan, 0.5, 0.5),
        (math.inf, 0.0, 0.0),
    ):
        with pytest.raises(InvalidProbabilityError):
            Probabilities(*values)


def test_perfect_predictions_have_zero_loss_and_full_accuracy() -> None:
    predictions = [
        Probabilities(1.0, 0.0, 0.0),
        Probabilities(0.0, 1.0, 0.0),
        Probabilities(0.0, 0.0, 1.0),
    ]
    outcomes = [H, D, A]

    assert brier_score(predictions, outcomes) == 0.0
    assert log_loss(predictions, outcomes) == 0.0
    assert accuracy(predictions, outcomes) == 1.0


def test_uniform_prediction_known_brier_and_log_loss() -> None:
    uniform = Probabilities(1 / 3, 1 / 3, 1 / 3)
    assert brier_score([uniform], [H]) == pytest.approx(2 / 3)
    assert log_loss([uniform], [H]) == pytest.approx(math.log(3))
    # Ties default to home in class order.
    assert accuracy([uniform], [H]) == 1.0
    assert accuracy([uniform], [A]) == 0.0


def test_confident_wrong_prediction_is_heavily_penalized() -> None:
    predictions = [Probabilities(1.0, 0.0, 0.0)]
    outcomes = [A]

    assert brier_score(predictions, outcomes) == pytest.approx(2.0)
    assert log_loss(predictions, outcomes, epsilon=1e-3) == pytest.approx(math.log(1000.0))
    assert accuracy(predictions, outcomes) == 0.0


def test_metrics_average_over_samples_and_argmax_is_deterministic() -> None:
    predictions = [
        Probabilities(0.7, 0.2, 0.1),
        Probabilities(0.1, 0.2, 0.7),
    ]
    outcomes = [H, D]

    # Brier sample 1: 0.3^2 + 0.2^2 + 0.1^2 = 0.14
    # Brier sample 2: 0.1^2 + (0.2-1)^2 + 0.7^2 = 0.01 + 0.64 + 0.49 = 1.14
    assert brier_score(predictions, outcomes) == pytest.approx((0.14 + 1.14) / 2)
    assert log_loss(predictions, outcomes) == pytest.approx((-math.log(0.7) - math.log(0.2)) / 2)
    assert accuracy(predictions, outcomes) == 0.5
    assert accuracy([Probabilities(0.2, 0.5, 0.3)], [D]) == 1.0
    assert accuracy([Probabilities(0.2, 0.3, 0.5)], [A]) == 1.0


def test_reliability_bins_per_outcome_and_pooled() -> None:
    prediction = Probabilities(0.2, 0.3, 0.5)
    predictions = [prediction, prediction]
    outcomes = [H, A]

    home_bins = reliability_bins(predictions, outcomes, n_bins=10, outcome=H)
    assert len(home_bins) == 1
    assert home_bins[0].lower == pytest.approx(0.2)
    assert home_bins[0].upper == pytest.approx(0.3)
    assert home_bins[0].count == 2
    assert home_bins[0].mean_predicted == pytest.approx(0.2)
    assert home_bins[0].observed_rate == pytest.approx(0.5)
    assert home_bins[0].gap == pytest.approx(-0.3)

    draw_bins = reliability_bins(predictions, outcomes, n_bins=10, outcome=D)
    assert draw_bins[0].lower == pytest.approx(0.3)
    assert draw_bins[0].observed_rate == 0.0
    assert draw_bins[0].gap == pytest.approx(0.3)

    pooled = reliability_bins(predictions, outcomes, n_bins=10)
    assert [item.count for item in pooled] == [2, 2, 2]
    assert [item.lower for item in pooled] == pytest.approx([0.2, 0.3, 0.5])
    assert [item.observed_rate for item in pooled] == pytest.approx([0.5, 0.0, 0.5])
    assert expected_calibration_error(predictions, outcomes, n_bins=10) == pytest.approx(0.2)


def test_reliability_bin_boundaries_place_probability_one_in_last_bin() -> None:
    bins = reliability_bins(
        [Probabilities(1.0, 0.0, 0.0)],
        [H],
        n_bins=5,
        outcome=H,
    )
    assert len(bins) == 1
    assert bins[0].lower == pytest.approx(0.8)
    assert bins[0].upper == pytest.approx(1.0)
    assert bins[0].count == 1
    assert bins[0].observed_rate == 1.0


def test_metric_helpers_validate_inputs() -> None:
    prediction = Probabilities(0.5, 0.3, 0.2)
    with pytest.raises(ValueError, match="equal length"):
        brier_score([prediction], [H, D])
    for function in (brier_score, log_loss, accuracy, reliability_bins):
        with pytest.raises(ValueError, match="at least one prediction"):
            function([], [])
    with pytest.raises(ValueError, match="n_bins"):
        reliability_bins([prediction], [H], n_bins=0)
    with pytest.raises(ValueError, match="epsilon"):
        log_loss([prediction], [H], epsilon=0.0)
    with pytest.raises(ValueError, match="epsilon"):
        log_loss([prediction], [H], epsilon=1.0)
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([prediction], [H], n_bins=0)
