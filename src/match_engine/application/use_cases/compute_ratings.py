"""Compute Elo ratings from stored matches and persist pre-match snapshots.

Phase 2: pure chronological replay in ``domain.elo``; this use case loads the
stored matches, runs the engine, replaces the snapshot table atomically, and
returns a report for rendering.
"""

import json
from dataclasses import asdict, dataclass
from datetime import datetime

from match_engine.application.errors import DataNotIngestedError
from match_engine.application.ports import Clock, MatchRepository, RatingsRepository
from match_engine.domain.elo import (
    EloConfig,
    EloHistory,
    EloSnapshot,
    TeamRating,
    compute_elo_history,
)


@dataclass(frozen=True, slots=True)
class ComputeRatingsReport:
    """Everything the ``ratings`` command needs to display one run."""

    config: EloConfig
    computed_at: datetime
    match_count: int
    snapshot_count: int
    team_count: int
    seasons_regressed: int
    final_ratings: tuple[TeamRating, ...]
    highest: EloSnapshot | None
    lowest: EloSnapshot | None


class ComputeRatingsUseCase:
    """Replay all matches through the Elo engine and store the snapshots."""

    def __init__(
        self,
        *,
        matches: MatchRepository,
        ratings: RatingsRepository,
        clock: Clock,
    ) -> None:
        self._matches = matches
        self._ratings = ratings
        self._clock = clock

    def run(self, config: EloConfig | None = None) -> ComputeRatingsReport:
        """Compute ratings with ``config`` (defaults to decision D-005)."""
        cfg = config if config is not None else EloConfig()
        stored = self._matches.all_matches()
        if not stored:
            raise DataNotIngestedError(
                "no matches stored; run 'match-engine ingest' before computing ratings"
            )

        history: EloHistory = compute_elo_history(stored, cfg)
        computed_at = self._clock.now()
        self._ratings.replace_ratings(
            history.snapshots,
            computed_at=computed_at,
            config_json=json.dumps(asdict(cfg), sort_keys=True),
            match_count=len(stored),
        )
        return ComputeRatingsReport(
            config=cfg,
            computed_at=computed_at,
            match_count=len(stored),
            snapshot_count=len(history.snapshots),
            team_count=len(history.final_ratings),
            seasons_regressed=history.seasons_regressed,
            final_ratings=history.final_ratings,
            highest=history.highest,
            lowest=history.lowest,
        )
