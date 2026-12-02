"""scorito_jointopt (WP9) — the global joint simulation optimizer / contrarian engine (ADR-0012).

Scores a candidate ``Entry`` over a Common-Random-Numbers ``RichUniverse`` tournament sample and optimizes
a SWAPPABLE objective ``J(entry)``:

* ``ev``      — ``mean_k S_e[k]`` (recovers the additive expected-points optimum; EV gain over the existing
  pipeline is ~0 by ADR-0012's decomposition — the value is the non-linear functional below).
* ``p_win``   — ``P(finish strictly above the field)`` (needs a field of opponents; refuses without one).
* ``e_prize`` — ``E[tiered prize]`` under a parametrized :class:`PrizeTable` + tie-split.

CONSUMES (never modifies) ``scorito_contracts`` / ``scorito_tournament`` (``RichUniverse`` +
``simulate_rich``) / ``scorito_scorelines`` (``predicted_table`` / ``rank_surface``). The output
``FieldSimReport`` is the opaque ``field_sim`` object ``StrategyService.build_entry(..., field_sim=report)``
routes to ``ObjectiveContext.field_sim`` unchanged — ZERO strategy re-plumbing. Every contrarian number
ships with its Monte-Carlo SE + the R6 disclaimer (the field is an unmeasured proxy; ``p_win`` is
directional, never validated).
"""

from __future__ import annotations

from .config import JointOptSettings, get_jointopt_settings
from .errors import (
    FieldRequiredError,
    JointOptError,
    MissingGroupTeamsError,
    OptimizerError,
    ProvisionalRulesError,
    ScoringShareError,
    UniverseScoringError,
    UnknownObjectiveError,
)
from .ev_recovery import (
    additive_expected_points_from_sample,
    ev_recovery_report,
    per_category_means,
)
from .field import FieldModel, FocalInflationField, MarketField, MixedField
from .interface import JointOptimizerProtocol, JointOptServiceProtocol
from .objective_fn import (
    evaluate_objective,
    expected_rank,
    j_e_prize,
    j_ev,
    j_p_win,
)
from .optimize import JointOptimizer, candidate_to_entry
from .service import (
    JointOptService,
    assert_rules_ok,
    candidates_by_match,
    fixture_geometry,
    score_field,
    used_rule_paths,
)
from .types import (
    R6_DISCLAIMER,
    EntryCandidate,
    FieldSimReport,
    FocalInflationConfig,
    MetricSE,
    MixedFieldConfig,
    PrizeTable,
    normalized_shares,
)
from .universe_scorer import (
    build_team_shares,
    player_goals_for_universe,
    precompute_player_goals,
    sample_player_goals,
    score_entry_on_universe,
    score_entry_over_sample,
)

__all__ = [
    # config
    "JointOptSettings",
    "get_jointopt_settings",
    # types
    "EntryCandidate",
    "FieldSimReport",
    "FocalInflationConfig",
    "MetricSE",
    "MixedFieldConfig",
    "PrizeTable",
    "R6_DISCLAIMER",
    "normalized_shares",
    # universe scorer + player-goal sampler
    "score_entry_on_universe",
    "score_entry_over_sample",
    "sample_player_goals",
    "player_goals_for_universe",
    "precompute_player_goals",
    "build_team_shares",
    # ev recovery (the falsifiable anchor)
    "ev_recovery_report",
    "additive_expected_points_from_sample",
    "per_category_means",
    # objective functionals
    "j_ev",
    "j_p_win",
    "j_e_prize",
    "expected_rank",
    "evaluate_objective",
    # field
    "FieldModel",
    "FocalInflationField",
    "MarketField",
    "MixedField",
    # optimize
    "JointOptimizer",
    "candidate_to_entry",
    # service
    "JointOptService",
    "assert_rules_ok",
    "used_rule_paths",
    "fixture_geometry",
    "candidates_by_match",
    "score_field",
    # interface (protocols)
    "JointOptimizerProtocol",
    "JointOptServiceProtocol",
    # errors
    "JointOptError",
    "ProvisionalRulesError",
    "FieldRequiredError",
    "UnknownObjectiveError",
    "ScoringShareError",
    "UniverseScoringError",
    "MissingGroupTeamsError",
    "OptimizerError",
]
