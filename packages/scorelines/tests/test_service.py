"""ScorelineService tests: provisional gate, stage-1 output shape/invariants, verified rules."""

from __future__ import annotations

import pytest
from scorito_contracts import Confidence, FixtureDraw, GridSource, Phase
from scorito_scorelines import ProvisionalRulesError, ScorelineService
from scorito_scorelines.config import ScorelinesSettings

from .conftest import make_match, make_rules, poisson_grid, team


def _draw(matches, groups):
    return FixtureDraw(matches=tuple(matches), groups=groups)


def test_pick_match_returns_ev_pick_with_alternatives(rules):
    svc = ScorelineService(ScorelinesSettings(top_alternatives_k=3))
    grid = poisson_grid("M1", 1.4, 1.0, max_goals=8)
    pick = svc.pick_match(grid, Phase.GROUP, rules)
    assert pick.match_id == "M1"
    assert pick.home_goals >= 0 and pick.away_goals >= 0
    assert pick.expected_points >= 0
    assert pick.grid_source == GridSource.MARKET
    assert len(pick.top_alternatives) == 3


def test_grid_source_echoed(rules):
    svc = ScorelineService()
    grid = poisson_grid("HIST", 1.2, 1.1, max_goals=8, source=GridSource.HISTORY)
    pick = svc.pick_match(grid, Phase.GROUP, rules)
    assert pick.grid_source == GridSource.HISTORY


def test_provisional_gate_strict_raises():
    svc = ScorelineService(ScorelinesSettings(strict_rules=True))
    provisional = make_rules(exact_source=Confidence.PROVISIONAL)
    grid = poisson_grid("P", 1.2, 1.0, max_goals=8)
    with pytest.raises(ProvisionalRulesError) as exc:
        svc.pick_match(grid, Phase.GROUP, provisional)
    assert "match.GROUP.exact" in exc.value.provisional_paths


def test_provisional_gate_nonstrict_proceeds():
    svc = ScorelineService(ScorelinesSettings(strict_rules=False))
    provisional = make_rules(exact_source=Confidence.PROVISIONAL)
    grid = poisson_grid("P", 1.2, 1.0, max_goals=8)
    pick = svc.pick_match(grid, Phase.GROUP, provisional)  # should NOT raise
    assert pick.match_id == "P"


def test_verified_rules_pass_gate(verified_rules):
    svc = ScorelineService(ScorelinesSettings(strict_rules=True))
    grid = poisson_grid("V", 1.3, 0.9, max_goals=8)
    pick = svc.pick_match(grid, Phase.GROUP, verified_rules)  # verified yaml -> no raise
    assert pick.expected_points > 0


def test_pick_scorelines_count_and_invariants(rules):
    svc = ScorelineService(ScorelinesSettings(top_alternatives_k=3))
    grids = [poisson_grid(f"G{i}", 1.0 + 0.1 * i, 0.9, max_goals=8) for i in range(6)]
    picks = svc.pick_scorelines(grids, rules=rules)
    assert len(picks) == 6
    for p in picks:
        assert p.home_goals >= 0 and p.away_goals >= 0
        assert p.expected_points >= 0
        assert len(p.top_alternatives) == 3


def test_pick_scorelines_empty_raises(rules):
    svc = ScorelineService()
    from scorito_scorelines import IncompleteFixtureError

    with pytest.raises(IncompleteFixtureError):
        svc.pick_scorelines([], rules=rules)


def test_determinism_same_inputs_same_picks(rules):
    grids = [poisson_grid(f"D{i}", 1.2, 1.0, max_goals=8) for i in range(4)]
    svc = ScorelineService()
    a = svc.pick_scorelines(grids, rules=rules)
    b = svc.pick_scorelines(grids, rules=rules)
    assert [(p.home_goals, p.away_goals, p.expected_points) for p in a] == [
        (p.home_goals, p.away_goals, p.expected_points) for p in b
    ]


def test_full_group_phase_shape_72_picks(verified_rules):
    """A full 12-group draw -> 72 stage-1 picks (uses coupling 'off' for the pure-count check)."""
    svc = ScorelineService(ScorelinesSettings(coupling_mode="off", top_alternatives_k=3))
    matches = []
    grids = []
    groups = {}
    letters = "ABCDEFGHIJKL"
    for letter in letters:
        teams = [team(f"{letter}{k}") for k in range(4)]
        groups[letter] = tuple(teams)
        pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
        for pi, (i, j) in enumerate(pairs):
            mid = f"G_{letter}_{pi:02d}"
            matches.append(make_match(mid, teams[i], teams[j], group=letter))
            grids.append(poisson_grid(mid, 1.2, 1.0, max_goals=8))
    draw = _draw(matches, groups)
    picks = svc.pick_group_stage(grids, draw, verified_rules, standings={})
    assert len(picks) == 72
    for p in picks:
        assert p.expected_points >= 0
        assert p.home_goals >= 0 and p.away_goals >= 0
        assert len(p.top_alternatives) == 3
