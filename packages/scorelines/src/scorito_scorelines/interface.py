"""Public Protocols for WP3 — referenced by downstream (WP6 strategy / WP8 orchestration).

Downstream depends on these Protocols, not the concrete ``ScorelineService``. The EV machinery
(``ev_surface``) is exposed so WP6 can re-rank candidate scorelines under a contrarian objective
without re-running the optimizer.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from scorito_contracts import (
    FixtureDraw,
    GroupStandingProbs,
    Phase,
    ScoreGrid,
    ScorelinePick,
    ScoringRules,
)


@runtime_checkable
class ScorelineOptimizer(Protocol):
    """Turns per-match ScoreGrids into EV-maximizing ScorelinePicks (mode-free)."""

    def pick_match(self, grid: ScoreGrid, phase: Phase, rules: ScoringRules) -> ScorelinePick:
        """Stage-1 independent per-match argmax of true E[points]; fills ``top_alternatives``."""
        ...

    def pick_scorelines(
        self,
        grids: list[ScoreGrid],
        fixtures: FixtureDraw,
        rules: ScoringRules,
        phase: Phase = Phase.GROUP,
    ) -> list[ScorelinePick]:
        """Stage-1: all picks as independent per-match argmaxes."""
        ...

    def pick_group_stage(
        self,
        grids: list[ScoreGrid],
        fixtures: FixtureDraw,
        rules: ScoringRules,
        standings: dict[str, GroupStandingProbs],
        phase: Phase = Phase.GROUP,
    ) -> list[ScorelinePick]:
        """Stage-2: coupling-aware picks (per-group local search over standings EV)."""
        ...

    def ev_surface(
        self, grid: ScoreGrid, phase: Phase, rules: ScoringRules
    ) -> dict[tuple[int, int], float]:
        """Full per-cell EV map (basis for ``top_alternatives`` and WP6 re-ranking)."""
        ...
