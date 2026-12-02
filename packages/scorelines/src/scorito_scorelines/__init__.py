"""scorito_scorelines (WP3) — EV-maximizing group scoreline picks (mode-free) + standings coupling.

The edge is the DECISION layer: true E[Scorito points] over the full ScoreGrid (never the mode),
then a per-group local search that couples the 6 picks through the implied final table to capture
standings EV. Rule-agnostic: all scoring constants come from ``ScoringRules`` (config data).
"""

from __future__ import annotations

from .config import ScorelinesSettings, get_scorelines_settings
from .errors import (
    DegenerateGridError,
    IncompleteFixtureError,
    ProvisionalRulesError,
    ScorelinesError,
)
from .ev import (
    argmax_scoreline,
    expected_points,
    expected_points_for_pick,
    modal_scoreline,
    rank_surface,
    used_rule_paths,
    validate_grid,
)
from .interface import ScorelineOptimizer
from .service import ScorelineService
from .standings_coupling import couple_group, predicted_table, standings_ev

__all__ = [
    # service / interface
    "ScorelineService",
    "ScorelineOptimizer",
    # config
    "ScorelinesSettings",
    "get_scorelines_settings",
    # ev
    "argmax_scoreline",
    "expected_points",
    "expected_points_for_pick",
    "modal_scoreline",
    "rank_surface",
    "used_rule_paths",
    "validate_grid",
    # standings coupling
    "couple_group",
    "predicted_table",
    "standings_ev",
    # errors
    "ScorelinesError",
    "ProvisionalRulesError",
    "DegenerateGridError",
    "IncompleteFixtureError",
]
