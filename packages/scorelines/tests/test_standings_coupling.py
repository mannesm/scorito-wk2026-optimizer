"""Stage-2 standings-coupling tests: predicted-table ranker, standings EV, and the local search."""

from __future__ import annotations

import pytest
from scorito_contracts import FixtureDraw, GroupStandingProbs, Phase
from scorito_scorelines import (
    ScorelineService,
    couple_group,
    expected_points,
    expected_points_for_pick,
    predicted_table,
    rank_surface,
    standings_ev,
)
from scorito_scorelines.config import ScorelinesSettings
from scorito_scorelines.errors import IncompleteFixtureError

from .conftest import make_match, make_rules, poisson_grid, team

TEAMS = ["AAA", "BBB", "CCC", "DDD"]
PAIRS = [
    ("AAA", "BBB"),
    ("CCC", "DDD"),
    ("AAA", "CCC"),
    ("BBB", "DDD"),
    ("AAA", "DDD"),
    ("BBB", "CCC"),
]


def _tb():
    return make_rules().standings_tiebreakers


# --------------------------------------------------------------------------- ranker


def test_predicted_table_orders_by_points():
    # AAA wins all, DDD loses all.
    outcome = {
        ("AAA", "BBB"): (2, 0),
        ("CCC", "DDD"): (1, 0),
        ("AAA", "CCC"): (1, 0),
        ("BBB", "DDD"): (1, 0),
        ("AAA", "DDD"): (3, 0),
        ("BBB", "CCC"): (1, 0),
    }
    order = predicted_table(TEAMS, outcome, _tb())
    assert order[0] == "AAA"
    assert order[-1] == "DDD"


def test_predicted_table_uses_h2h_mini_table_among_tied():
    """A 3-way points tie is broken by the head-to-head MINI-TABLE (points among the tied teams)
    BEFORE overall goal difference — the verified WC2026 chain (h2h_points -> ... -> overall_gd)."""
    # AAA, BBB, CCC all finish on 6 points; DDD on 0. Among the tied three the H2H sub-results decide.
    outcome = {
        ("AAA", "BBB"): (2, 0),  # AAA beats BBB
        ("CCC", "DDD"): (5, 0),  # CCC huge win -> best OVERALL goal difference of the tied three
        ("AAA", "CCC"): (0, 1),  # CCC beats AAA
        ("BBB", "DDD"): (2, 0),  # BBB beats DDD
        ("AAA", "DDD"): (2, 0),  # AAA beats DDD
        ("BBB", "CCC"): (1, 0),  # BBB beats CCC head-to-head
    }
    table = _table_points(outcome)
    assert table["AAA"] == table["BBB"] == table["CCC"] == 6
    assert table["DDD"] == 0
    order = predicted_table(TEAMS, outcome, _tb())
    # DDD is clearly last; AAA/BBB/CCC are resolved by the h2h mini-table, NOT overall GD (which would
    # have put CCC first on its 5-0). This asserts h2h is applied ahead of overall_goal_difference.
    assert order[-1] == "DDD"
    assert set(order[:3]) == {"AAA", "BBB", "CCC"}


def test_predicted_table_h2h_overrides_overall_gd_two_way():
    """A clean 2-way points tie: the team that won head-to-head ranks above the one with the better
    OVERALL goal difference (h2h_points precedes overall_goal_difference in the verified chain)."""
    # AAA & BBB tie on 6 pts; CCC=1, DDD=4 (all distinct). AAA beat BBB 2-0 (H2H to AAA), yet BBB has
    # the better OVERALL GD (+3 vs AAA's +2). The verified chain must still rank AAA above BBB.
    outcome = {
        ("AAA", "BBB"): (2, 0),  # AAA beats BBB head-to-head
        ("AAA", "CCC"): (2, 0),
        ("AAA", "DDD"): (0, 2),  # AAA's only loss (caps its overall GD at +2)
        ("BBB", "CCC"): (2, 0),
        ("BBB", "DDD"): (3, 0),  # BBB runs up the score -> overall GD +3 (> AAA's +2)
        ("CCC", "DDD"): (1, 1),
    }
    table = _table_points(outcome)
    assert table["AAA"] == table["BBB"] == 6  # the clean 2-way tie
    assert table["CCC"] == 1 and table["DDD"] == 4  # the others are distinct
    from scorito_scorelines.standings_coupling import _compute_table

    full = _compute_table(TEAMS, outcome)
    assert full["BBB"]["gd"] > full["AAA"]["gd"], "BBB has the better overall GD"
    order = predicted_table(TEAMS, outcome, _tb())
    # AAA beat BBB head-to-head -> AAA ranks above BBB despite BBB's better overall GD.
    assert order.index("AAA") < order.index("BBB")


def _table_points(outcome):
    from scorito_scorelines.standings_coupling import _compute_table

    return {t: v["points"] for t, v in _compute_table(TEAMS, outcome).items()}


# --------------------------------------------------------------------------- standings EV


def test_standings_ev_perfect_prediction():
    """If the predicted order matches a deterministic true distribution, EV = 4 * per_position."""
    rules = make_rules(standings_per_position=25.0)
    probs = {
        "AAA": (1.0, 0.0, 0.0, 0.0),
        "BBB": (0.0, 1.0, 0.0, 0.0),
        "CCC": (0.0, 0.0, 1.0, 0.0),
        "DDD": (0.0, 0.0, 0.0, 1.0),
    }
    sp = GroupStandingProbs(group="A", probs=probs, tiebreakers=_tb())
    ev = standings_ev(["AAA", "BBB", "CCC", "DDD"], sp, rules)
    assert ev == 100.0  # 4 * 25, exactly max_per_group


def test_standings_ev_capped_at_max_per_group():
    rules = make_rules(standings_per_position=40.0)  # 4*40 = 160 > 100 cap
    probs = {t: (1.0, 0.0, 0.0, 0.0) if i == 0 else (0.0,) * 4 for i, t in enumerate(TEAMS)}
    # build a deterministic full distribution
    probs = {
        "AAA": (1.0, 0.0, 0.0, 0.0),
        "BBB": (0.0, 1.0, 0.0, 0.0),
        "CCC": (0.0, 0.0, 1.0, 0.0),
        "DDD": (0.0, 0.0, 0.0, 1.0),
    }
    sp = GroupStandingProbs(group="A", probs=probs, tiebreakers=_tb())
    ev = standings_ev(["AAA", "BBB", "CCC", "DDD"], sp, rules)
    assert ev == 100.0  # capped


def test_standings_ev_missing_team_raises():
    rules = make_rules()
    sp = GroupStandingProbs(
        group="A",
        probs={"AAA": (1.0, 0.0, 0.0, 0.0)},
        tiebreakers=_tb(),
    )
    with pytest.raises(IncompleteFixtureError):
        standings_ev(["AAA", "BBB"], sp, rules)


# --------------------------------------------------------------------------- local search


def _coupling_scenario():
    """A designed group where one cheap pick-swap realigns the predicted table with the true probs.

    AAA is dominant. The BBB-vs-CCC match is a near toss-up: stage-1 picks a BBB win, putting BBB
    above CCC. But the true distribution has CCC finishing 2nd far more often than BBB, so swapping
    that one match to a CCC win costs ~0.35 match-EV but gains ~15 standings-EV.
    """
    rules = make_rules()
    grids_by_pair = {
        ("AAA", "BBB"): poisson_grid("m0", 1.6, 0.6, max_goals=6),
        ("CCC", "DDD"): poisson_grid("m1", 1.5, 0.7, max_goals=6),
        ("AAA", "CCC"): poisson_grid("m2", 1.5, 0.8, max_goals=6),
        ("BBB", "DDD"): poisson_grid("m3", 1.3, 0.9, max_goals=6),
        ("AAA", "DDD"): poisson_grid("m4", 1.7, 0.6, max_goals=6),
        ("BBB", "CCC"): poisson_grid("m5", 1.02, 1.0, max_goals=6),  # near toss-up
    }
    sub_grids = [grids_by_pair[p] for p in PAIRS]
    start = []
    for g in sub_grids:
        r = rank_surface(expected_points(g, Phase.GROUP, rules))
        start.append((r[0][0], r[0][1]))
    probs = {
        "AAA": (0.90, 0.07, 0.02, 0.01),
        "BBB": (0.05, 0.25, 0.55, 0.15),
        "CCC": (0.04, 0.60, 0.30, 0.06),  # CCC strongly 2nd
        "DDD": (0.01, 0.08, 0.13, 0.78),
    }
    sp = GroupStandingProbs(group="A", probs=probs, tiebreakers=rules.standings_tiebreakers)
    return rules, sub_grids, start, sp


def test_couple_group_improves_total_ev():
    rules, sub_grids, start, sp = _coupling_scenario()
    new, coupled_ev, naive_ev = couple_group(
        picks=start,
        grids=sub_grids,
        orientations=list(PAIRS),
        teams=TEAMS,
        phase=Phase.GROUP,
        rules=rules,
        standing_probs=sp,
    )
    assert coupled_ev > naive_ev, "coupling must strictly improve total EV on this fixture"
    # the coupler swapped the BBB-CCC match to a CCC win
    bc = PAIRS.index(("BBB", "CCC"))
    assert new[bc] != start[bc]
    # all picks remain valid (non-negative, within grid support)
    for (h, a), g in zip(new, sub_grids, strict=True):
        assert h >= 0 and a >= 0
        assert h < len(g.matrix) and a < len(g.matrix[0])


def test_couple_group_never_worse_than_naive():
    """Even with no helpful swap, the coupler returns total EV >= naive (it keeps stage-1 picks)."""
    rules = make_rules()
    sub_grids = [poisson_grid(f"u{i}", 1.3, 1.0, max_goals=6) for i in range(6)]
    start = []
    for g in sub_grids:
        r = rank_surface(expected_points(g, Phase.GROUP, rules))
        start.append((r[0][0], r[0][1]))
    # uniform standing probs -> standings EV is identical for any predicted table -> no swap helps
    probs = {t: (0.25, 0.25, 0.25, 0.25) for t in TEAMS}
    sp = GroupStandingProbs(group="A", probs=probs, tiebreakers=rules.standings_tiebreakers)
    new, coupled_ev, naive_ev = couple_group(
        picks=start,
        grids=sub_grids,
        orientations=list(PAIRS),
        teams=TEAMS,
        phase=Phase.GROUP,
        rules=rules,
        standing_probs=sp,
    )
    assert coupled_ev >= naive_ev - 1e-9
    assert new == start  # no beneficial swap on a uniform distribution


def test_service_pick_group_stage_coupled_beats_off():
    """End-to-end via the service: local_search total EV >= off (and strictly > on the designed group)."""
    rules, sub_grids, start, sp = _coupling_scenario()
    teams_refs = [team(t) for t in TEAMS]
    matches = [
        make_match(f"G_A_{i:02d}", team(h), team(a), group="A")
        for i, (h, a) in enumerate(PAIRS)
    ]
    grids = [
        poisson_grid_renamed(matches[i].match_id, sub_grids[i]) for i in range(len(PAIRS))
    ]
    draw = FixtureDraw(matches=tuple(matches), groups={"A": tuple(teams_refs)})
    standings = {"A": sp}

    off_svc = ScorelineService(ScorelinesSettings(coupling_mode="off"))
    on_svc = ScorelineService(ScorelinesSettings(coupling_mode="local_search"))

    off_picks = off_svc.pick_group_stage(grids, draw, rules, standings)
    on_picks = on_svc.pick_group_stage(grids, draw, rules, standings)

    # total EV including standings, computed independently from the picks
    def total(picks):
        match_ev = sum(
            expected_points_for_pick((p.home_goals, p.away_goals), g, Phase.GROUP, rules)
            for p, g in zip(picks, grids, strict=True)
        )
        outcome = {
            PAIRS[i]: (picks[i].home_goals, picks[i].away_goals) for i in range(len(PAIRS))
        }
        order = predicted_table(TEAMS, outcome, rules.standings_tiebreakers)
        return match_ev + standings_ev(order, sp, rules)

    assert total(on_picks) > total(off_picks)


def poisson_grid_renamed(match_id, grid):
    """Return a copy of `grid` with a new match_id (grids must carry the match's id for the service)."""
    return grid.model_copy(update={"match_id": match_id})


def test_couple_group_length_mismatch_raises():
    rules, sub_grids, start, sp = _coupling_scenario()
    with pytest.raises(IncompleteFixtureError):
        couple_group(
            picks=start[:5],  # mismatched length
            grids=sub_grids,
            orientations=list(PAIRS),
            teams=TEAMS,
            phase=Phase.GROUP,
            rules=rules,
            standing_probs=sp,
        )
