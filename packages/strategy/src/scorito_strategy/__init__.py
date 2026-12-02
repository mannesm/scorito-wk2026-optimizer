"""scorito_strategy (WP6) — entry assembly, objective selector, fill-sheet + sanity, submission.

This is the package that emits the deliverable: it assembles the submittable ``Entry`` from the WP3
``ScorelinePick[]`` / WP4 ``TopscorerPick[]`` / WP5 ``ChampionPick`` (passed IN — WP6 does NOT run
those packages), scores it under a swappable, rule-agnostic objective (``ev_points`` MVP,
``expected_rank`` default per ADR-0009, ``p_win`` upside stub), and renders the human-readable
fill-sheet + sanity panel for manual entry into the Scorito app (ADR-0002).
"""

from __future__ import annotations

from .assemble import (
    GROUP_SCORELINE_COUNT,
    GROUP_USED_RULE_PATHS,
    assemble_entry,
    compute_entry_hash,
    expected_total_points,
    scoring_rules_digest,
    used_rule_paths,
)
from .config import StrategySettings, get_strategy_settings
from .errors import (
    EntryAssemblyError,
    FillSheetError,
    ProvisionalRulesError,
    StrategyError,
    UnknownObjectiveError,
)
from .fillsheet import ParsedFillSheet, parse_fill_sheet, render_fill_sheet
from .interface import (
    Objective,
    ObjectiveContext,
    SubmissionAdapter,
    SubmissionResult,
)
from .objective import (
    EvPointsObjective,
    ExpectedRankObjective,
    PWinObjective,
    available_objectives,
    get_objective,
)
from .sanity import component_budget, render_sanity_panel
from .service import StrategyOutputs, StrategyService
from .submit import ManualFillSheetAdapter, PlaywrightAdapter

__all__ = [
    # service
    "StrategyService",
    "StrategyOutputs",
    # config
    "StrategySettings",
    "get_strategy_settings",
    # assemble
    "assemble_entry",
    "expected_total_points",
    "compute_entry_hash",
    "scoring_rules_digest",
    "used_rule_paths",
    "GROUP_SCORELINE_COUNT",
    "GROUP_USED_RULE_PATHS",
    # objective
    "Objective",
    "ObjectiveContext",
    "EvPointsObjective",
    "ExpectedRankObjective",
    "PWinObjective",
    "get_objective",
    "available_objectives",
    # fillsheet
    "render_fill_sheet",
    "parse_fill_sheet",
    "ParsedFillSheet",
    # sanity
    "render_sanity_panel",
    "component_budget",
    # submission
    "SubmissionAdapter",
    "SubmissionResult",
    "ManualFillSheetAdapter",
    "PlaywrightAdapter",
    # errors
    "StrategyError",
    "ProvisionalRulesError",
    "EntryAssemblyError",
    "UnknownObjectiveError",
    "FillSheetError",
]
