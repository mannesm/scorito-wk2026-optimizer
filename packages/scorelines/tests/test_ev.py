"""EV kernel tests: mode != argmax, non-stacking, rule-agnosticism, tie-break, degenerate guards."""

from __future__ import annotations

import math

import pytest
from scorito_contracts import Phase
from scorito_scorelines import (
    DegenerateGridError,
    argmax_scoreline,
    expected_points,
    expected_points_for_pick,
    modal_scoreline,
    rank_surface,
)
from scorito_scorelines.config import ScorelinesSettings

from .conftest import grid_from_matrix, make_rules, poisson_grid


def _oracle_ev(pick, matrix, *, exact, toto, stack):
    """Independent EV oracle (deliberately different formulation than the implementation).

    Non-stacking: per cell, points = exact if exact-hit else toto if result-hit else 0.
    Stacking: points = (toto if result-hit) + (exact if exact-hit).
    """
    ph, pa = pick

    def sign(x):
        return (x > 0) - (x < 0)

    ev = 0.0
    for i, row in enumerate(matrix):
        for j, p in enumerate(row):
            exact_hit = (ph == i) and (pa == j)
            toto_hit = sign(ph - pa) == sign(i - j)
            if stack >= 1.0:
                pts = (toto if toto_hit else 0.0) + (exact if exact_hit else 0.0)
            else:
                pts = exact if exact_hit else (toto if toto_hit else 0.0)
            ev += p * pts
    return ev


def test_mode_is_not_the_argmax_canonical_draw_trap(rules):
    """Mode = 1-1 (most-probable single cell) but EV pick = a decisive score.

    Build a grid where 1-1 is the single most-probable cell, yet draw mass is split across many
    draw cells while home-win mass concentrates on 1-0 — so 1-0 earns more toto+exact EV.
    """
    # 3x3 grid. matrix[h][a] (rows = home goals, cols = away goals).
    # 1-1 is the single most-probable cell (the mode), but home-win mass is large and SPREAD across
    # 1-0 / 2-0 so a decisive home pick wins on EV while no single home cell beats 1-1.
    matrix = [
        [0.02, 0.05, 0.03],  # 0-0, 0-1, 0-2
        [0.18, 0.20, 0.05],  # 1-0, 1-1, 1-2  <- 1-1 = 0.20 is the modal cell
        [0.17, 0.05, 0.00],  # 2-0, 2-1, 2-2
    ]
    # normalize
    s = sum(sum(r) for r in matrix)
    matrix = [[x / s for x in r] for r in matrix]
    grid = grid_from_matrix("DRAWTRAP", matrix)

    mode_h, mode_a, _ = modal_scoreline(grid)
    assert (mode_h, mode_a) == (1, 1), "fixture should have 1-1 as the mode"

    h, a, ev, _alts = argmax_scoreline(grid, Phase.GROUP, rules)
    assert (h, a) != (mode_h, mode_a), "EV pick must NOT equal the mode"
    # the EV pick is a home win (decisive), not the 1-1 draw
    assert h > a


def test_argmax_matches_independent_oracle(rules):
    grid = poisson_grid("ORC", lam_home=1.4, lam_away=1.0, max_goals=8)
    surface = expected_points(grid, Phase.GROUP, rules)
    # the implementation's argmax
    h, a, ev, _ = argmax_scoreline(grid, Phase.GROUP, rules)
    # brute-force oracle over the same candidate window
    settings = ScorelinesSettings()
    clamp = settings.candidate_clamp_max_goals
    assert clamp is not None
    best: tuple[int, int, float] = (-1, -1, float("-inf"))
    for ph in range(min(clamp + 1, len(grid.matrix))):
        for pa in range(min(clamp + 1, len(grid.matrix[0]))):
            oev = _oracle_ev((ph, pa), grid.matrix, exact=45.0, toto=30.0, stack=0.0)
            if oev > best[2]:
                best = (ph, pa, oev)
    assert (h, a) == (best[0], best[1])
    assert math.isclose(ev, best[2], rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(surface[(h, a)], ev, rel_tol=1e-12)


def test_argmax_ge_every_other_candidate(rules):
    grid = poisson_grid("MAXCHK", lam_home=2.1, lam_away=0.9, max_goals=8)
    surface = expected_points(grid, Phase.GROUP, rules)
    best_ev = max(surface.values())
    h, a, ev, _ = argmax_scoreline(grid, Phase.GROUP, rules)
    assert math.isclose(ev, best_ev)
    for pick, pev in surface.items():
        assert ev + 1e-9 >= pev, f"{pick} has higher EV than the chosen pick"


def test_argmax_ge_mode_ev(rules):
    grid = poisson_grid("MGE", lam_home=1.6, lam_away=1.3, max_goals=8)
    h, a, ev, _ = argmax_scoreline(grid, Phase.GROUP, rules)
    mh, ma, _ = modal_scoreline(grid)
    mode_ev = expected_points_for_pick((mh, ma), grid, Phase.GROUP, rules)
    assert ev + 1e-9 >= mode_ev


def test_strong_favorite_low_total_picks_low_decisive(favorite_low_total_grid, rules):
    h, a, ev, _ = argmax_scoreline(favorite_low_total_grid, Phase.GROUP, rules)
    assert h > a, "strong favorite should be a home win"
    assert h + a <= 2, f"expected a low decisive score, got {h}-{a}"


def test_non_stacking_uses_points_for_match(rules):
    """A cell that is both exact-correct AND toto-correct earns max(exact, toto), not the sum."""
    # single-cell grid at 1-0: pick 1-0 is exact + toto.
    matrix = [[0.0, 0.0], [1.0, 0.0]]
    grid = grid_from_matrix("ONECELL", matrix)
    ev = expected_points_for_pick((1, 0), grid, Phase.GROUP, rules)
    assert ev == 45.0, "non-stacking: exact only (45), not 45+30"


def test_stacking_flag_changes_ev():
    matrix = [[0.0, 0.0], [1.0, 0.0]]
    grid = grid_from_matrix("ONECELL", matrix)
    non_stack = make_rules(stack=0.0)
    stacked = make_rules(stack=1.0)
    assert expected_points_for_pick((1, 0), grid, Phase.GROUP, non_stack) == 45.0
    assert expected_points_for_pick((1, 0), grid, Phase.GROUP, stacked) == 75.0


def test_rescale_45_30_to_90_60_keeps_relative_picks():
    """The exact:toto ratio (1.5:1) is invariant, so the argmax pick is unchanged under rescale."""
    grid = poisson_grid("RESCALE", lam_home=1.5, lam_away=1.1, max_goals=8)
    base = make_rules(exact=45.0, toto=30.0)
    doubled = make_rules(exact=90.0, toto=60.0)
    p1 = argmax_scoreline(grid, Phase.GROUP, base)
    p2 = argmax_scoreline(grid, Phase.GROUP, doubled)
    assert (p1[0], p1[1]) == (p2[0], p2[1])
    assert math.isclose(p2[2], 2.0 * p1[2], rel_tol=1e-9)


def test_top_alternatives_sorted_and_excludes_winner(rules):
    grid = poisson_grid("ALTS", lam_home=1.4, lam_away=1.0, max_goals=8)
    settings = ScorelinesSettings(top_alternatives_k=3)
    h, a, ev, alts = argmax_scoreline(grid, Phase.GROUP, rules, settings=settings)
    assert len(alts) == 3
    # winner excluded
    assert all((ah, aa) != (h, a) for (ah, aa, _e) in alts)
    # strictly descending EV (or equal) and all <= winner EV
    evs = [e for (_h, _a, e) in alts]
    assert evs == sorted(evs, reverse=True)
    assert all(e <= ev + 1e-12 for e in evs)


def test_deterministic_tiebreak_prefers_fewer_goals_then_home():
    """On a uniform grid every pick's EV is mathematically equal (each result class has the same
    mass and every cell the same probability), so the choice is decided purely by the deterministic
    tie-break: fewest total goals first, then home-favored. Float accumulation noise must NOT defeat
    this (EV is quantized before the secondary keys apply)."""
    n = 3
    matrix = [[1.0 / (n * n)] * n for _ in range(n)]
    grid = grid_from_matrix("UNIFORM", matrix)
    rules = make_rules()
    ranked = rank_surface(expected_points(grid, Phase.GROUP, rules))
    # 0-0 has the fewest total goals -> it is the deterministic winner despite float-noisy EVs.
    assert (ranked[0][0], ranked[0][1]) == (0, 0)
    # the run-to-run determinism guarantee: same input -> identical order.
    again = rank_surface(expected_points(grid, Phase.GROUP, rules))
    assert ranked == again


def test_tiebreak_prefers_home_when_totals_equal():
    """Among equal-EV cells with the same total goals, the home-favored cell ranks higher."""
    # Build a grid where 1-0 and 0-1 (both total 1) tie on EV: symmetric mass.
    matrix = [
        [0.30, 0.20],  # 0-0, 0-1
        [0.20, 0.30],  # 1-0, 1-1
    ]
    grid = grid_from_matrix("SYM", matrix)
    rules = make_rules()
    surface = expected_points(grid, Phase.GROUP, rules)
    # 1-0 (home) vs 0-1 (away): same total goals; 1-0 should outrank 0-1 if their EVs are within tol.
    ranked = rank_surface(surface)
    order = [(h, a) for (h, a, _e) in ranked]
    assert order.index((1, 0)) < order.index((0, 1))


def test_empty_grid_raises():
    with pytest.raises(DegenerateGridError):
        expected_points(grid_from_matrix("EMPTY", [[]]), Phase.GROUP, make_rules())


def test_grid_not_summing_to_one_raises():
    matrix = [[0.1, 0.1], [0.1, 0.1]]  # sums to 0.4
    with pytest.raises(DegenerateGridError):
        expected_points(grid_from_matrix("BAD", matrix), Phase.GROUP, make_rules())


def test_negative_mass_raises():
    matrix = [[1.2, -0.2], [0.0, 0.0]]  # sums to 1 but has negative mass
    with pytest.raises(DegenerateGridError):
        expected_points(grid_from_matrix("NEG", matrix), Phase.GROUP, make_rules())
