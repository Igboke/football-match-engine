"""Shared loading and validation of the latest saved model artifact.

``evaluate``, ``predict``, and ``backtest`` all need the same contract: a model
run must exist, its artifact must load, and its feature list must match the
metadata saved with that run. Keeping this in one place avoids three subtly
different copies of the same failure handling.
"""

from match_engine.application.dtos import StoredModelRun
from match_engine.application.errors import ModelArtifactError, ModelNotTrainedError
from match_engine.application.ports import ModelStore, TrainedModel


def load_latest_validated_model(
    store: ModelStore, *, command: str
) -> tuple[StoredModelRun, TrainedModel]:
    """Load and validate the newest model run for ``command``.

    ``command`` is the CLI command name used in the actionable error message
    (for example ``"predict"``).
    """
    stored = store.latest_run()
    if stored is None:
        raise ModelNotTrainedError(
            f"no trained model found; run 'match-engine train' before {command}"
        )
    run_id = stored.metadata.run_id
    try:
        model = store.load_model(run_id)
    except Exception as exc:  # noqa: BLE001 - wrap any artifact read failure
        raise ModelArtifactError(
            f"could not load model artifact for run {run_id} "
            f"({exc}); retrain with 'match-engine train'"
        ) from exc
    if tuple(model.feature_names) != tuple(stored.metadata.feature_names):
        raise ModelArtifactError(
            f"model artifact for run {run_id} has features "
            f"{tuple(model.feature_names)!r}, expected "
            f"{tuple(stored.metadata.feature_names)!r}; "
            "retrain with 'match-engine train'"
        )
    return stored, model
