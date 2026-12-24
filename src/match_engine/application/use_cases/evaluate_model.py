"""Read the latest saved training run for the ``evaluate`` command.

Verifies that the model artifact can actually be loaded and matches the saved
metadata's feature list before reporting the run's held-out metrics.
"""

from match_engine.application.dtos import StoredModelRun
from match_engine.application.model_artifacts import load_latest_validated_model
from match_engine.application.ports import ModelStore


class EvaluateModelUseCase:
    """Load and validate the most recent training run without retraining."""

    def __init__(self, *, store: ModelStore) -> None:
        self._store = store

    def run(self) -> StoredModelRun:
        """Return latest run metadata/paths or raise an actionable error."""
        stored, _model = load_latest_validated_model(self._store, command="evaluate")
        return stored
