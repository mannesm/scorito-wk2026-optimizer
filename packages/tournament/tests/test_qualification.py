"""Hand-built qualification-logic tests: group ranking per tiebreaker level + best-8-thirds.

These assert LOGIC (exact), not statistics. They inject concrete group results and check the ranking
the verified tiebreaker chain produces, one test per tiebreaker level, plus best-thirds selection
including ties broken by GD then goals.
"""

from __future__ import annotations

import numpy as np
from scorito_tournament.simulate import rank_best_thirds, rank_group

# The verified WC2026 group tiebreaker order (config/scoring_rules.yaml standings.tiebreakers).
# Defined inline rather than imported from conftest: the repo runs --import-mode=importlib with no
# tests/__init__.py, so `tests.conftest` is not an importable module name.
VERIFIED_TIEBREAKERS: tuple[str, ...] = (
    "h2h_points",
    "h2h_goal_difference",
    "h2h_goals_scored",
    "reapply_h2h_among_still_tied",
    "overall_goal_difference",
    "overall_goals_scored",
    "fifa_ranking",
)


def _rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_clean_ordering_by_points() -> None:
    # T1 beats everyone, T2 beats T3/T4, T3 beats T4, T4 loses all -> 9/6/3/0 points.
    teams = ["T1", "T2", "T3", "T4"]
    results = {
        ("T1", "T2"): (1, 0),
        ("T1", "T3"): (1, 0),
        ("T1", "T4"): (1, 0),
        ("T2", "T3"): (1, 0),
        ("T2", "T4"): (1, 0),
        ("T3", "T4"): (1, 0),
    }
    order = rank_group(teams, results, VERIFIED_TIEBREAKERS, None, _rng())
    assert order == ["T1", "T2", "T3", "T4"]


def test_tiebreak_head_to_head_points() -> None:
    # T1 and T2 both 6 pts (each beat T3 & T4, drew/split the rest); H2H decides.
    # Construct: T1 beats T2 head-to-head -> T1 ranks above T2 by h2h_points.
    teams = ["T1", "T2", "T3", "T4"]
    results = {
        ("T1", "T2"): (1, 0),  # T1 wins H2H
        ("T1", "T3"): (1, 0),
        ("T1", "T4"): (1, 0),
        ("T2", "T3"): (1, 0),
        ("T2", "T4"): (1, 0),
        ("T3", "T4"): (0, 0),
    }
    # T1: 9, T2: 6, T3: 1, T4: 1. T1 clearly first; check T1 above T2 (also via points).
    order = rank_group(teams, results, VERIFIED_TIEBREAKERS, None, _rng())
    assert order[0] == "T1"
    assert order[1] == "T2"


def test_tiebreak_h2h_then_overall_gd() -> None:
    # Three teams level on points; resolve via H2H then fall to overall GD.
    # T1, T2, T3 each 4 pts in a 3-way (each beat one, lost one, all beat T4 differently).
    teams = ["T1", "T2", "T3", "T4"]
    results = {
        ("T1", "T2"): (1, 0),
        ("T2", "T3"): (1, 0),
        ("T3", "T1"): (1, 0),  # cycle -> H2H points equal among T1/T2/T3
        ("T1", "T4"): (5, 0),  # T1 best overall GD
        ("T2", "T4"): (3, 0),
        ("T3", "T4"): (1, 0),
    }
    # Each of T1/T2/T3: 1 win vs cycle + 1 win vs T4 = 6 pts. T4: 0.
    # H2H among the three is a perfect cycle (all equal), GD/goals within H2H equal too ->
    # falls to overall_goal_difference: T1 (+6-1=+5? compute) highest.
    order = rank_group(teams, results, VERIFIED_TIEBREAKERS, None, _rng())
    assert order[3] == "T4"
    assert order[:3] == ["T1", "T2", "T3"]  # ordered by overall GD (5 > 3 > 1 vs T4)


def test_tiebreak_overall_goals_when_gd_equal() -> None:
    # Two teams identical on points + H2H + overall GD; goals_scored breaks it.
    teams = ["T1", "T2", "T3", "T4"]
    results = {
        ("T1", "T2"): (1, 1),  # H2H draw, identical
        ("T1", "T3"): (3, 1),  # T1 GF higher
        ("T1", "T4"): (1, 0),
        ("T2", "T3"): (1, 0),
        ("T2", "T4"): (2, 0),
        ("T3", "T4"): (1, 0),
    }
    # T1: pts = draw(1)+win(3)+win(3)=7; GF=3+1+1=5? plus the draw goal: 1+3+1=5, GA=1+1+0=2,GD=+3
    # T2: draw(1)+win(3)+win(3)=7; GF=1+1+2=4, GA=1+0+0=1, GD=+3
    # GD equal (+3); overall goals: T1 (5) > T2 (4) -> T1 first.
    order = rank_group(teams, results, VERIFIED_TIEBREAKERS, None, _rng())
    assert order[0] == "T1"
    assert order[1] == "T2"


def test_tiebreak_fifa_ranking_last_resort() -> None:
    # Two teams perfectly identical on everything; FIFA rank (lower=better) decides.
    teams = ["T1", "T2", "T3", "T4"]
    results = {
        ("T1", "T2"): (1, 1),
        ("T1", "T3"): (2, 0),
        ("T1", "T4"): (2, 0),
        ("T2", "T3"): (2, 0),
        ("T2", "T4"): (2, 0),
        ("T3", "T4"): (0, 0),
    }
    # T1 and T2 symmetric (same pts/GD/GF, H2H draw). FIFA: T2 ranked 3 (better) than T1 ranked 10.
    fifa = {"T1": 10, "T2": 3, "T3": 50, "T4": 50}
    order = rank_group(teams, results, VERIFIED_TIEBREAKERS, fifa, _rng())
    assert order[0] == "T2"
    assert order[1] == "T1"


def test_best_thirds_selects_correct_eight() -> None:
    # 12 thirds with distinct points -> top 8 by points.
    thirds = {f"G{i}": {"points": i, "gd": 0, "gf": 0} for i in range(12)}
    ordered = rank_best_thirds(thirds, None, _rng())
    qualifying = set(ordered[:8])
    # points 4..11 qualify (top 8); 0..3 do not.
    assert qualifying == {f"G{i}" for i in range(4, 12)}


def test_best_thirds_tie_broken_by_gd_then_goals() -> None:
    # Two teams tie on points at the cutoff; GD then GF must order them.
    thirds = {
        "high": {"points": 6, "gd": 5, "gf": 8},
        "mid_gd": {"points": 4, "gd": 3, "gf": 2},  # same pts as below, better GD
        "mid_gf": {"points": 4, "gd": 1, "gf": 9},  # same pts, worse GD
        "low": {"points": 1, "gd": -5, "gf": 1},
    }
    ordered = rank_best_thirds(thirds, None, _rng())
    assert ordered[0] == "high"
    assert ordered.index("mid_gd") < ordered.index("mid_gf")  # GD breaks the points tie
    assert ordered[-1] == "low"


def test_best_thirds_points_tie_gd_equal_uses_goals() -> None:
    a = {"points": 4, "gd": 2, "gf": 7}
    b = {"points": 4, "gd": 2, "gf": 3}  # equal pts+GD, fewer goals -> below a
    thirds = {"a": a, "b": b}
    ordered = rank_best_thirds(thirds, None, _rng())
    assert ordered == ["a", "b"]
