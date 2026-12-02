"""EV math + THE EDGE: the 4:2:1 multiplier makes a DEF beat an ATT, robustly across scales."""

from __future__ import annotations

import math

from scorito_contracts import Phase, Position
from scorito_topscorers.config import TopscorersSettings
from scorito_topscorers.ev import build_estimate_row, edge_report, expected_points
from scorito_topscorers.types import GoalEstimate

from .conftest import player


def _est(e_goals: float, backend: str = "market") -> GoalEstimate:
    from scorito_contracts import Confidence

    return GoalEstimate(
        expected_goals=e_goals,
        backend=backend,  # type: ignore[arg-type]
        confidence=Confidence.VERIFIED if backend == "market" else Confidence.PROVISIONAL,
    )


def test_expected_points_uses_verified_multiplier(real_rules, fav) -> None:
    # verified group: DEF=32, ATT=8
    d = player("d", "D", fav, Position.DEF, pen=True)
    a = player("a", "A", fav, Position.ATT)
    assert math.isclose(expected_points(d, 0.5, Phase.GROUP, real_rules), 0.5 * 32)
    assert math.isclose(expected_points(a, 0.9, Phase.GROUP, real_rules), 0.9 * 8)


def test_the_edge_def_beats_att_on_ev(real_rules, fav) -> None:
    """THE EDGE (AC#4): a DEF with E[goals]=0.5 (group) beats an ATT with E[goals]=0.9.

    0.5 * 32 = 16  >  0.9 * 8 = 7.2 — the position ratio, not the goal rate, drives selection.
    """
    d = player("d", "Penalty Defender", fav, Position.DEF, pen=True)
    a = player("a", "Star Striker", fav, Position.ATT)
    ev_def = expected_points(d, 0.5, Phase.GROUP, real_rules)
    ev_att = expected_points(a, 0.9, Phase.GROUP, real_rules)
    assert math.isclose(ev_def, 16.0)
    assert math.isclose(ev_att, 7.2)
    assert ev_def > ev_att  # THE EDGE


def test_edge_robust_to_per_goal_scale(real_rules, rules_64_32_16, fav) -> None:
    """AC#4: the DEF-over-ATT ranking holds for BOTH per-goal scales (4:2:1 ratio is stable)."""
    d = player("d", "Penalty Defender", fav, Position.DEF, pen=True)
    a = player("a", "Star Striker", fav, Position.ATT)
    for rules in (real_rules, rules_64_32_16):
        assert (
            expected_points(d, 0.5, Phase.GROUP, rules)
            > expected_points(a, 0.9, Phase.GROUP, rules)
        )


def test_r8_floor_flag(real_rules, backup_gk) -> None:
    settings = TopscorersSettings()
    # a GK is EXCLUDED by default (R8): never selectable, never edge, regardless of E[goals]
    row = build_estimate_row(backup_gk, _est(0.0), Phase.GROUP, real_rules, settings=settings)
    assert row.excluded is True
    assert row.selectable is False
    assert row.is_edge is False
    # even a non-trivial keeper scorer line (off a mis-join etc.) stays excluded -> not selectable
    row2 = build_estimate_row(backup_gk, _est(0.3), Phase.GROUP, real_rules, settings=settings)
    assert row2.selectable is False
    assert row2.excluded is True


def test_def_position_aware_floor(real_rules, fav) -> None:
    """A DEF needs a higher floor (0.45) than MID/ATT — noisy DEF lines must not clear it."""
    settings = TopscorersSettings()
    pen_def = player("pd", "Pen Def", fav, Position.DEF, pen=True)
    # below the DEF floor (0.45): not selectable despite the 4x multiplier
    low = build_estimate_row(pen_def, _est(0.30), Phase.GROUP, real_rules, settings=settings)
    assert low.floor_used == 0.45
    assert low.clears_floor is False and low.selectable is False
    # strong DEF scorer odds clear the DEF floor -> selectable (KEEP THE EDGE)
    high = build_estimate_row(pen_def, _est(0.50), Phase.GROUP, real_rules, settings=settings)
    assert high.clears_floor is True and high.selectable is True


def test_edge_flag_only_for_penalty_setpiece_non_att(real_rules, fav) -> None:
    settings = TopscorersSettings()
    pen_def = player("pd", "Pen Def", fav, Position.DEF, pen=True)
    plain_def = player("xd", "Plain Def", fav, Position.DEF)
    setp_mid = player("sm", "SetP Mid", fav, Position.MID, setp=True)
    striker = player("st", "Striker", fav, Position.ATT, pen=True)  # ATT excluded from edge

    # use E[goals] above each position's floor (DEF 0.45, MID 0.20)
    assert build_estimate_row(pen_def, _est(0.5), Phase.GROUP, real_rules, settings=settings).is_edge
    assert not build_estimate_row(plain_def, _est(0.5), Phase.GROUP, real_rules, settings=settings).is_edge
    assert build_estimate_row(setp_mid, _est(0.3), Phase.GROUP, real_rules, settings=settings).is_edge
    assert not build_estimate_row(striker, _est(0.9), Phase.GROUP, real_rules, settings=settings).is_edge


def test_edge_report_surfaces_def_and_top_attacker(real_rules, fav) -> None:
    settings = TopscorersSettings()
    pen_def = player("pd", "Pen Def", fav, Position.DEF, pen=True)
    striker = player("st", "Striker", fav, Position.ATT)
    rows = [
        build_estimate_row(pen_def, _est(0.5), Phase.GROUP, real_rules, settings=settings),
        build_estimate_row(striker, _est(0.9), Phase.GROUP, real_rules, settings=settings),
    ]
    report = edge_report(rows, Phase.GROUP)
    assert any(r.player.player_id == "pd" for r in report.edge_players)
    assert math.isclose(report.top_attacker_expected_points, 0.9 * 8)
    # the edge player's EV beats the top striker's EV
    assert report.edge_players[0].expected_points > report.top_attacker_expected_points
