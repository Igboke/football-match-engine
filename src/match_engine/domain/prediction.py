"""A complete, ranked prediction record (decision D-007).

Pure data and invariants: one upcoming fixture's calibrated base probabilities,
the bounded context-adjusted final probabilities, the fixed confidence tier,
and all provenance needed for a human-readable decision-support sheet and
prospective evaluation.
"""

import math
from dataclasses import dataclass
from datetime import date, datetime

from match_engine.domain.errors import InvalidPredictionError
from match_engine.domain.models import ContextSignal, Fixture, Outcome, Probabilities
from match_engine.domain.tiers import ConfidenceTier


@dataclass(frozen=True, slots=True)
class Prediction:
    """One fixture's full prediction row with provenance."""

    fixture: Fixture
    rank: int
    base_probabilities: Probabilities
    final_probabilities: Probabilities
    predicted_outcome: Outcome
    confidence_tier: ConfidenceTier
    context_signal: ContextSignal
    context_cache_hit: bool
    log_odds_shift: float
    provisional: bool
    provisional_reasons: tuple[str, ...]
    data_as_of: date | None
    what_would_change_this: str
    model_run_id: str
    model_git_sha: str
    predicted_at: datetime

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise InvalidPredictionError("rank must be an integer >= 1")
        if not isinstance(self.context_signal, ContextSignal):
            raise InvalidPredictionError("context_signal must be a ContextSignal")
        if not isinstance(self.context_cache_hit, bool):
            raise InvalidPredictionError("context_cache_hit must be a boolean")
        if not math.isfinite(self.log_odds_shift):
            raise InvalidPredictionError("log_odds_shift must be finite")
        if self.provisional and not self.provisional_reasons:
            raise InvalidPredictionError(
                "provisional predictions must include at least one provisional reason"
            )
        for reason in self.provisional_reasons:
            if not isinstance(reason, str) or not reason.strip():
                raise InvalidPredictionError("provisional reasons must be non-empty strings")
        if self.data_as_of is not None and (
            not isinstance(self.data_as_of, date) or isinstance(self.data_as_of, datetime)
        ):
            raise InvalidPredictionError("data_as_of must be a date or None")
        for name, value in (
            ("what_would_change_this", self.what_would_change_this),
            ("model_run_id", self.model_run_id),
            ("model_git_sha", self.model_git_sha),
        ):
            if not isinstance(value, str) or not value.strip():
                raise InvalidPredictionError(f"{name} must be a non-empty string")
        if (
            not isinstance(self.predicted_at, datetime)
            or self.predicted_at.tzinfo is None
            or self.predicted_at.utcoffset() is None
        ):
            raise InvalidPredictionError("predicted_at must be timezone-aware")
