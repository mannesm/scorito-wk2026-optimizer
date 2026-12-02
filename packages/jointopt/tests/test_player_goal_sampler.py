"""Player-goal sampler: per-team multinomial; E[goals_p] == share_p x team goals; CRN pairing."""

from __future__ import annotations

import numpy as np
import pytest
from scorito_contracts import Phase
from scorito_jointopt import (
    build_team_shares,
    player_goals_for_universe,
    sample_player_goals,
)
from scorito_jointopt.errors import ScoringShareError
from scorito_tournament import RichUniverse


def _universe_with_goals(goals: dict[str, int]) -> RichUniverse:
    return RichUniverse(
        champion="A1",
        reached={t: Phase.GROUP for t in goals},
        group_rank={t: 1 for t in goals},
        group_tables={"A": tuple(goals)},
        group_results=(),
        group_goals=dict(goals),
    )


def test_goals_sum_back_to_team_total() -> None:
    """A team's player goals always sum back to its realized team goals (multinomial conservation)."""
    shares = {"A1": {"A1_p1": 0.7, "A1_p2": 0.3}}
    u = _universe_with_goals({"A1": 5})
    rng = np.random.default_rng(0)
    for _ in range(50):
        pg = sample_player_goals(u, shares, rng)
        assert pg["A1_p1"] + pg["A1_p2"] == 5


def test_expectation_equals_share_times_team_goals() -> None:
    """E[goals_p] over CRN universes == share_p x E[team group goals] (the EV-recovery property).

    We hold the team goals fixed at a known value across many universes and assert the per-player mean
    converges to share_p x team_goals (a clean multinomial-mean check).
    """
    shares = {"A1": {"A1_p1": 0.7, "A1_p2": 0.3}}
    team_goals = 10
    n = 1500
    p1 = np.empty(n)
    p2 = np.empty(n)
    for k in range(n):
        u = _universe_with_goals({"A1": team_goals})
        pg = player_goals_for_universe(u, k, shares, seed=123, crn=True)
        p1[k] = pg["A1_p1"]
        p2[k] = pg["A1_p2"]
    assert p1.mean() == pytest.approx(0.7 * team_goals, abs=0.25)
    assert p2.mean() == pytest.approx(0.3 * team_goals, abs=0.25)


def test_expectation_with_varying_team_goals() -> None:
    """When team goals VARY per universe, E[goals_p] == share_p x E[team goals] (the marginal identity)."""
    shares = {"A1": {"A1_p1": 0.6, "A1_p2": 0.4}}
    rng_goals = np.random.default_rng(7)
    n = 1500
    team_goal_draws = rng_goals.poisson(4.0, size=n).astype(int)
    p1 = np.empty(n)
    for k in range(n):
        u = _universe_with_goals({"A1": int(team_goal_draws[k])})
        pg = player_goals_for_universe(u, k, shares, seed=55, crn=True)
        p1[k] = pg["A1_p1"]
    expected = 0.6 * team_goal_draws.mean()
    assert p1.mean() == pytest.approx(expected, abs=0.15)


def test_crn_reproducible() -> None:
    """Universe #k gives identical player goals on repeat (CRN: paired across candidate entries)."""
    shares = {"A1": {"A1_p1": 0.5, "A1_p2": 0.5}, "B1": {"B1_p1": 0.5, "B1_p2": 0.5}}
    u = _universe_with_goals({"A1": 3, "B1": 4})
    a = player_goals_for_universe(u, 17, shares, seed=999, crn=True)
    b = player_goals_for_universe(u, 17, shares, seed=999, crn=True)
    assert a == b


def test_zero_goals_attributes_zero() -> None:
    shares = {"A1": {"A1_p1": 0.7, "A1_p2": 0.3}}
    u = _universe_with_goals({"A1": 0})
    pg = player_goals_for_universe(u, 0, shares, seed=1, crn=True)
    assert pg == {"A1_p1": 0, "A1_p2": 0}


def test_build_team_shares_normalizes() -> None:
    shares = build_team_shares(
        {"A1_p1": 0.7, "A1_p2": 0.3, "B1_p1": 2.0, "B1_p2": 2.0},
        {"A1": ["A1_p1", "A1_p2"], "B1": ["B1_p1", "B1_p2"]},
    )
    assert sum(shares["A1"].values()) == pytest.approx(1.0)
    assert shares["B1"]["B1_p1"] == pytest.approx(0.5)


def test_build_team_shares_missing_egoals_raises() -> None:
    with pytest.raises(ScoringShareError):
        build_team_shares({"A1_p1": 0.7}, {"A1": ["A1_p1", "A1_p2"]})
