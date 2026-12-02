"""Expected Scorito topscorer points = E[goals | phase] x per-goal[position].

THE EDGE (WP4 §4, AC#4) is a math consequence of the LOCKED 4:2:1 ratio: a DEF/GK goal is worth up
to 4x an ATT goal, so a penalty-taking defender on a group-winning favorite who scores at half the
rate of a star striker still has ~2x the EV. This module makes that ranking visible.

R8 GUARD (AC, correctness watch-list): the high position multiplier must NOT pick a non-scoring
keeper or a noisy-lined defender. We require a POSITION-AWARE real E[goals | phase] floor (config:
DEF needs a much higher floor than MID/ATT because the 4x multiplier amplifies noisy DEF lines) and
exclude GK entirely by default (a keeper topscorer is essentially never correct). Candidates below
their floor are flagged ``clears_floor=False``; excluded positions are flagged ``excluded=True``;
``selectable`` is the actual selection gate. THE EDGE is kept: a penalty/set-piece-taking DEF/MID
with strong scorer odds clears its floor and is selected.
"""

from __future__ import annotations

from collections.abc import Sequence

from scorito_contracts import Phase, Player, Position, ScoringRules

from .config import TopscorersSettings
from .types import EdgeReport, GoalEstimate, PlayerGoalEstimate


def expected_points(player: Player, e_goals: float, phase: Phase, rules: ScoringRules) -> float:
    """expected_points = e_goals * rules.per_goal_points(phase, player.position).

    The per-goal multiplier is read from the verified ScoringRules — never hardcoded (CLAUDE.md).
    """
    per_goal = rules.per_goal_points(phase, player.position)
    return e_goals * per_goal


def build_estimate_row(
    player: Player,
    estimate: GoalEstimate,
    phase: Phase,
    rules: ScoringRules,
    *,
    settings: TopscorersSettings,
) -> PlayerGoalEstimate:
    """Assemble one ranking-table row: EV, position-aware R8 floor/exclusion, and the EDGE flag."""
    pos = player.position.value
    per_goal = rules.per_goal_points(phase, player.position)
    e_goals = estimate.expected_goals
    ev = e_goals * per_goal
    floor = settings.floor_for_position(pos)
    clears_floor = e_goals >= floor
    excluded = settings.is_excluded(pos)  # GK by default (R8: a keeper topscorer is never correct)
    selectable = clears_floor and not excluded
    is_edge = _is_edge_candidate(player, e_goals, ev, selectable, settings)
    return PlayerGoalEstimate(
        player=player,
        phase=phase,
        expected_goals=e_goals,
        expected_points=ev,
        backend=estimate.backend,
        confidence=estimate.confidence,
        clears_floor=clears_floor,
        excluded=excluded,
        is_edge=is_edge,
        per_goal_value=per_goal,
        floor_used=floor,
        selectable=selectable,
    )


def _is_edge_candidate(
    player: Player,
    e_goals: float,
    ev: float,
    selectable: bool,
    settings: TopscorersSettings,
) -> bool:
    """An under-priced high-multiplier goal source: a DEF/MID who is a real scoring threat.

    Heuristic (qualitative per WP4 §7 — Scorito publishes no ownership): a position in the configured
    edge classes that (a) is SELECTABLE (clears its position-aware floor AND is not excluded — so an
    excluded GK can never be 'edge'), (b) is a penalty or set-piece taker (a realistic DEF/MID goal
    source), and (c) clears the configured EV threshold. KEEPS THE EDGE: a penalty/set-piece-taking
    DEF or MID with strong scorer odds clears its floor and is flagged.
    """
    if not selectable:
        return False
    if player.position.value not in settings.edge_positions:
        return False
    if not (player.is_penalty_taker or player.is_set_piece_taker):
        return False
    return ev >= settings.edge_min_expected_points


def edge_report(
    ranking: Sequence[PlayerGoalEstimate], phase: Phase
) -> EdgeReport:
    """Flag DEF/GK + MID penalty/set-piece takers whose EV beats the top ATT pick.

    Sorts the flagged edge players by EV descending and records the best ATT EV for the human
    sanity panel's 'beats the star striker' comparison.
    """
    edge_players = sorted(
        (row for row in ranking if row.is_edge),
        key=lambda r: r.expected_points,
        reverse=True,
    )
    att_evs = [r.expected_points for r in ranking if r.player.position is Position.ATT]
    top_att = max(att_evs) if att_evs else 0.0
    return EdgeReport(
        phase=phase,
        edge_players=tuple(edge_players),
        top_attacker_expected_points=top_att,
    )
