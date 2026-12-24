"""Read the latest saved training run for the ``evaluate`` command.

Verifies that the model artifact can actually be loaded and matches the saved
metadata's feature list before reporting the run's held-out metrics.
"""

from match_engine.application.dtos import StoredModelRun
from match_engine.application.errors import ModelArtifactError, ModelNotTrainedError
from match_engine.application.ports import ModelStore


class EvaluateModelUseCase:
    """Load and validate the most recent training run without retraining."""

    def __init__(self, *, store: ModelStore) -> None:
        self._store = store

    def run(self) -> StoredModelRun:
        """Return latest run metadata/paths or raise an actionable error."""
        stored = self._store.latest_run()
        if stored is None:
            raise ModelNotTrainedError(
                "no trained model found; run 'match-engine train' before evaluate"
            )
        run_id = stored.metadata.run_id
        try:
            model = self._store.load_model(run_id)
        except Exception as exc:  # noqa: BLE001 - wrap any artifact read failure
            raise ModelArtifactError(
                f"could not load model artifact for run {run_id} "
                f"({exc}); retrain with 'match-engine train'"
            ) from exc
        if tuple(model.feature_names) != stored.metadata.feature_names:
            raise ModelArtifactError(
                f"model artifact for run {run_id} has features "
                f"{tuple(model.feature_names)!r}, expected "
                f"{stored.metadata.feature_names!r}; retrain with 'match-engine train'"
            )
        return stored
