"""Scikit-learn trainer adapter tests (no network, small toy matrices)."""

from datetime import date

import pytest

from match_engine.adapters.models.sklearn_trainer import SklearnModelTrainer
from match_engine.application.dtos import CalibrationMethod, ModelKind
from match_engine.domain.features import FEATURE_NAMES, FeatureRow
from match_engine.domain.models import Outcome, Probabilities


def _row(
    number: int,
    outcome: Outcome,
    *,
    elo_diff: float,
    form_for: float = 0.0,
) -> FeatureRow:
    features = [0.0] * len(FEATURE_NAMES)
    features[0] = elo_diff
    features[1] = 1.0
    features[4] = form_for
    return FeatureRow(
        match_id=f"m{number}",
        league_code="E0",
        season="2023/24",
        match_date=date(2023, 8, 1),
        features=tuple(features),
        outcome=outcome,
    )


def _separable_rows() -> tuple[FeatureRow, ...]:
    rows: list[FeatureRow] = []
    number = 0
    for _ in range(12):
        for outcome, elo_diff in (
            (Outcome.HOME, 200.0),
            (Outcome.DRAW, 0.0),
            (Outcome.AWAY, -200.0),
        ):
            rows.append(_row(number, outcome, elo_diff=elo_diff, form_for=elo_diff / 10.0))
            number += 1
    return tuple(rows)


@pytest.mark.parametrize("kind", list(ModelKind))
@pytest.mark.parametrize("calibration", list(CalibrationMethod))
def test_all_kind_and_calibration_combinations_produce_valid_probabilities(
    kind: ModelKind, calibration: CalibrationMethod
) -> None:
    trainer = SklearnModelTrainer()
    rows = _separable_rows()
    feature_names = ("elo_diff", "home_advantage")

    model = trainer.fit(
        rows,
        feature_names=feature_names,
        kind=kind,
        calibration=calibration,
        seed=42,
    )
    predictions = model.predict_proba(rows)
    repeated = trainer.fit(
        rows,
        feature_names=feature_names,
        kind=kind,
        calibration=calibration,
        seed=42,
    ).predict_proba(rows)

    assert model.feature_names == feature_names
    assert len(predictions) == len(rows)
    for prediction, again in zip(predictions, repeated, strict=True):
        assert isinstance(prediction, Probabilities)
        assert sum(prediction.as_tuple()) == pytest.approx(1.0)
        for probability in prediction.as_tuple():
            assert 0.0 <= probability <= 1.0
        assert again.as_tuple() == pytest.approx(prediction.as_tuple())
    # Empty prediction requests return an empty tuple.
    assert model.predict_proba(()) == ()


def test_model_can_predict_from_a_feature_subset() -> None:
    rows = _separable_rows()
    trainer = SklearnModelTrainer()
    model = trainer.fit(
        rows,
        feature_names=("elo_diff",),
        kind=ModelKind.MULTINOMIAL,
        calibration=CalibrationMethod.NONE,
        seed=1,
    )

    predictions = model.predict_proba(rows[:3])

    assert model.feature_names == ("elo_diff",)
    assert len(predictions) == 3
    assert all(isinstance(item, Probabilities) for item in predictions)


@pytest.mark.parametrize("kind", list(ModelKind))
@pytest.mark.parametrize("calibration", list(CalibrationMethod))
def test_constant_class_training_is_supported(
    kind: ModelKind, calibration: CalibrationMethod
) -> None:
    rows = tuple(_row(index, Outcome.HOME, elo_diff=float(index)) for index in range(6))
    model = SklearnModelTrainer().fit(
        rows,
        feature_names=("elo_diff",),
        kind=kind,
        calibration=calibration,
        seed=42,
    )

    predictions = model.predict_proba(rows)

    assert all(prediction.home == pytest.approx(1.0) for prediction in predictions)
    assert all(prediction.draw == pytest.approx(0.0) for prediction in predictions)
    assert all(prediction.away == pytest.approx(0.0) for prediction in predictions)


def test_two_class_training_expands_missing_class_to_zero_probability() -> None:
    rows = (
        _row(0, Outcome.HOME, elo_diff=2.0),
        _row(1, Outcome.HOME, elo_diff=1.0),
        _row(2, Outcome.DRAW, elo_diff=0.0),
        _row(3, Outcome.DRAW, elo_diff=-1.0),
    )
    model = SklearnModelTrainer().fit(
        rows,
        feature_names=("elo_diff",),
        kind=ModelKind.MULTINOMIAL,
        calibration=CalibrationMethod.NONE,
        seed=3,
    )

    predictions = model.predict_proba(rows)

    assert all(prediction.away == pytest.approx(0.0) for prediction in predictions)
    assert all(
        prediction.home + prediction.draw == pytest.approx(1.0) for prediction in predictions
    )


def test_calibration_falls_back_to_uncalibrated_when_classes_are_tiny() -> None:
    # Only one home win exists, so calibration's internal stratified CV cannot
    # be constructed for the home label; the model still fits without error.
    rows = (
        _row(0, Outcome.HOME, elo_diff=3.0),
        _row(1, Outcome.DRAW, elo_diff=0.0),
        _row(2, Outcome.DRAW, elo_diff=0.1),
        _row(3, Outcome.AWAY, elo_diff=-2.0),
        _row(4, Outcome.AWAY, elo_diff=-3.0),
    )
    for kind in ModelKind:
        model = SklearnModelTrainer().fit(
            rows,
            feature_names=("elo_diff",),
            kind=kind,
            calibration=CalibrationMethod.SIGMOID,
            seed=42,
        )

        predictions = model.predict_proba(rows)

        assert len(predictions) == len(rows)
        assert all(sum(item.as_tuple()) == pytest.approx(1.0) for item in predictions)


def test_trainer_validates_configuration_and_inputs() -> None:
    with pytest.raises(ValueError, match="calibration_cv_folds"):
        SklearnModelTrainer(calibration_cv_folds=1)
    with pytest.raises(ValueError, match="max_iter"):
        SklearnModelTrainer(max_iter=0)
    trainer = SklearnModelTrainer()
    with pytest.raises(ValueError, match="zero rows"):
        trainer.fit(
            (),
            feature_names=("elo_diff",),
            kind=ModelKind.MULTINOMIAL,
            calibration=CalibrationMethod.NONE,
            seed=0,
        )
