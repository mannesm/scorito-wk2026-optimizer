"""Public Protocols other packages depend on (WP6 imports these, indifferent to backend).

``TopscorerSelector`` is the selection surface; ``EGoalsProvider`` is the goal-estimation surface
(market-primary / fallback hidden behind it). The service in ``service.py`` is one concrete
implementation; downstream depends on the Protocol, not the concrete class.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from scorito_contracts import Phase, Player, ScoringRules, TopscorerPick

from .types import GoalEstimate


@runtime_checkable
class EGoalsProvider(Protocol):
    """Estimate E[goals | phase] for one candidate. Market-primary, fallback-prior internally."""

    def estimate(self, player: Player, phase: Phase) -> GoalEstimate: ...


@runtime_checkable
class TopscorerSelector(Protocol):
    """Rank candidates by EV and return exactly ``rules.topscorer_count(phase)`` picks, EV-desc."""

    def pick_topscorers(
        self,
        phase: Phase,
        candidates: Sequence[Player],
        rules: ScoringRules,
        *,
        e_goals_provider: EGoalsProvider,
    ) -> list[TopscorerPick]: ...
