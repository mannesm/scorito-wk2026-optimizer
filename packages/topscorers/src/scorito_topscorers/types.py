"""Package-local diagnostics (NOT contracts).

These carry provenance (backend + confidence) and the EDGE flag for the human sanity panel and
tests. The cross-package deliverable stays ``scorito_contracts.TopscorerPick``; if the orchestration
layer needs backend/provenance on the pick itself, that is an OPEN-contract note to WP0 (WP4 §7) —
do not silently diverge from the contract.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict
from scorito_contracts import Confidence, Phase, Player

Backend = Literal["market", "fbref_xg"]


class TeamXGContext(BaseModel):
    """A team's own expected goals (xG) per phase match, for opponent-difficulty-aware aggregation.

    The topscorer E[goals] bug fix. This far from kickoff a player's anytime-scorer book exists for
    his team's matchday-1 match only, so his matched per-match lambda prices the MD1 OPPONENT only.
    Multiplying that rate by e_matches (or averaging the matched rates and multiplying) extrapolates
    the (often easy) opener's difficulty to all phase matches — inflating easy-opener teams.

    We instead estimate the player's SHARE of the team's goals from the match(es) where HE is priced
    and apply it to the team's ACTUAL phase goal total (which reflects the tougher unpriced opponents):

        share_p           = player_matched_lambda_sum / team_xg_over_HIS_matched_matches
        E[group]          = share_p * xg_total

    ``xg_by_snapshot_index`` is the team's OWN xG in each of its phase matches, ALIGNED 1:1 to the
    ``snapshots`` the provider holds for the team (same order); the aggregator picks out the entries
    for exactly the snapshots where THIS player name-matched, so a player priced in 1 of 3 booked
    matches still divides by only that one match's team xG. ``xg_total`` is the team's own xG summed
    over ALL its phase matches (booked or not). Both come from the de-vigged market grids (a side's
    grid lambda is its xG that match), extracted by the orchestration layer and PASSED IN
    (``scorito_topscorers`` never imports orchestration).

    When every match a player is priced in is the team's whole phase, ``sum(matched team xG) ==
    xg_total`` and E[group] reduces to the plain sum of his priced lambdas (a no-op).
    """

    model_config = ConfigDict(frozen=True)

    # team's own xG in each of its phase matches, aligned 1:1 to the provider's snapshot list order.
    xg_by_snapshot_index: tuple[float, ...]
    xg_total: float  # team's own xG over ALL its phase matches (the denominator's full-phase target)


class GoalEstimate(BaseModel):
    """E[goals] for a player over a phase, with the backend that produced it."""

    model_config = ConfigDict(frozen=True)

    expected_goals: float
    backend: Backend
    confidence: Confidence
    expected_matches: float = 1.0
    note: str = ""


class PlayerGoalEstimate(BaseModel):
    """A full ranking-table row: candidate + estimate + EV + the value flag."""

    model_config = ConfigDict(frozen=True)

    player: Player
    phase: Phase
    expected_goals: float
    expected_points: float
    backend: Backend
    confidence: Confidence
    clears_floor: bool  # E[goals | phase] >= the position-aware R8 floor
    excluded: bool = False  # position excluded from selection entirely (R8; GK by default)
    is_edge: bool  # under-priced high-multiplier DEF/GK/MID penalty/set-piece taker
    per_goal_value: float  # the position multiplier used (provenance for the EV)
    floor_used: float = 0.0  # the position-aware floor applied (spot-check provenance)
    selectable: bool = True  # clears the floor AND not excluded (the actual selection gate)


class EdgeReport(BaseModel):
    """THE EDGE diagnostic: high-value DEF/GK/MID penalty/set-piece takers worth surfacing."""

    model_config = ConfigDict(frozen=True)

    phase: Phase
    edge_players: tuple[PlayerGoalEstimate, ...]
    # the best raw ATT estimate, for the 'beats the star striker' comparison in the sanity panel
    top_attacker_expected_points: float = 0.0
