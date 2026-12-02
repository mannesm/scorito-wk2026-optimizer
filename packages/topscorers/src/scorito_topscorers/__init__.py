"""scorito_topscorers (WP4) — market-primary expected-goals topscorer EV selection.

THE EDGE (research §1, R8): topscorer EV is dominated by the LOCKED 4:2:1 position multiplier — a
DEF/GK goal is worth up to 4x an ATT goal. Penalty-taking / set-piece defenders and midfielders on
group-winning favorites beat star strikers on EV and are crowd-under-picked. This package surfaces
and selects them, with an R8 E[goals] floor so the multiplier never picks a non-scoring keeper.

Market-primary (de-vig anytime-goalscorer odds -> -ln(1-p) -> E[goals | phase]) with an explicit,
low-confidence per-player prior fallback. Pure-decision, offline, deterministic.
"""

from __future__ import annotations

from .config import TopscorersSettings, get_topscorers_settings
from .errors import (
    GoalEstimateError,
    MissingScorerOddsError,
    NoCandidatesError,
    PositionUnverifiedError,
    ProvisionalRuleError,
    TopscorerError,
)
from .ev import build_estimate_row, edge_report, expected_points
from .expected_goals import (
    devig_anytime_scorer,
    expected_matches_in_phase,
    expected_phase_goals,
    match_player_to_outcome,
    p_score_to_expected_goals,
    per_match_goal_rate,
)
from .interface import EGoalsProvider, TopscorerSelector
from .penalty_foldin import (
    NATIONAL_CURATED_SOURCE,
    PenaltyFoldinProvider,
    PenaltyTakerRecord,
    PenaltyTakerTable,
    folded_estimate,
    load_penalty_takers,
    parse_penalty_takers,
    penalty_e_goals,
    team_pen_rate_from_attack,
    team_pen_rates,
)
from .service import (
    MarketEGoalsProvider,
    TopscorerService,
    assert_rules_ok,
    contrarian_value_report,
    pick_topscorers,
    rank_candidates,
)
from .types import Backend, EdgeReport, GoalEstimate, PlayerGoalEstimate, TeamXGContext

__all__ = [
    # config
    "TopscorersSettings",
    "get_topscorers_settings",
    # expected_goals
    "devig_anytime_scorer",
    "p_score_to_expected_goals",
    "match_player_to_outcome",
    "per_match_goal_rate",
    "expected_matches_in_phase",
    "expected_phase_goals",
    # ev
    "expected_points",
    "build_estimate_row",
    "edge_report",
    # service
    "MarketEGoalsProvider",
    "TopscorerService",
    "assert_rules_ok",
    "rank_candidates",
    "pick_topscorers",
    "contrarian_value_report",
    # interface
    "EGoalsProvider",
    "TopscorerSelector",
    # curated penalty / set-piece E[goals] fold-in (no-market pick-driver)
    "PenaltyFoldinProvider",
    "PenaltyTakerTable",
    "PenaltyTakerRecord",
    "parse_penalty_takers",
    "load_penalty_takers",
    "penalty_e_goals",
    "team_pen_rate_from_attack",
    "team_pen_rates",
    "folded_estimate",
    "NATIONAL_CURATED_SOURCE",
    # types
    "Backend",
    "GoalEstimate",
    "PlayerGoalEstimate",
    "TeamXGContext",
    "EdgeReport",
    # errors
    "TopscorerError",
    "MissingScorerOddsError",
    "PositionUnverifiedError",
    "ProvisionalRuleError",
    "NoCandidatesError",
    "GoalEstimateError",
]
