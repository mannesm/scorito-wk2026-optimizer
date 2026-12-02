"""Public Protocols for WP9 — the field model + the joint optimizer surface.

Downstream consumers depend on these Protocols, not the concrete implementations. The :class:`FieldModel`
Protocol is the opponent sampler (ADR-0013); :class:`JointOptimizerProtocol` is the single optimization
entry point that returns ``(EntryCandidate, FieldSimReport)`` (ADR-0012 §"Integration path"). The
``FieldSimReport`` is the opaque object ``StrategyService.build_entry(..., field_sim=report)`` already routes
to ``ObjectiveContext.field_sim`` — WP9 changes NO strategy signature.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from scorito_contracts import FixtureDraw, ScoreGrid, ScoringRules
from scorito_tournament import RichUniverse

# re-exported so consumers import the field Protocol from the package interface.
from .field import FieldModel  # noqa: F401
from .types import EntryCandidate, FieldSimReport, PrizeTable


@runtime_checkable
class JointOptimizerProtocol(Protocol):
    """Maps a warm-start :class:`EntryCandidate` to an optimized candidate + its :class:`FieldSimReport`."""

    def optimize(
        self,
        entry0: EntryCandidate,
        *,
        universes: Sequence[RichUniverse],
        field_scores: np.ndarray | None,
        rules: ScoringRules,
        objective: str,
        candidates_by_match: Mapping[str, Sequence[tuple[int, int]]],
        fixture_orientation: Mapping[str, tuple[str, str]],
        group_of_match: Mapping[str, str],
        group_teams: Mapping[str, tuple[str, ...]],
        team_shares: Mapping[str, Mapping[str, float]],
        player_goals_cache: Sequence[Mapping[str, int]],
        prize_table: PrizeTable | None = ...,
    ) -> tuple[EntryCandidate, FieldSimReport]:
        """Optimize ``entry0`` for ``objective`` over the CRN universe sample + field."""
        ...


@runtime_checkable
class JointOptServiceProtocol(Protocol):
    """The high-level service: builds the field, scores it on the universes, and runs the optimizer."""

    def run(
        self,
        entry0: EntryCandidate,
        *,
        universes: Sequence[RichUniverse],
        rules: ScoringRules,
        draw: FixtureDraw,
        grids: Sequence[ScoreGrid],
        champion_probs: Mapping[str, float],
        topscorer_e_goals: Mapping[str, float],
    ) -> tuple[EntryCandidate, FieldSimReport]:
        """End-to-end: field -> field scores -> optimize -> (optimized candidate, report)."""
        ...
