"""EV-recovery (WP9 AC1): validating the ADDITIVE DECOMPOSITION (linearity of expectation).

ADR-0012's decomposition: ``S(e, ω)`` is additive across the four categories, so the JOINT mean (score each
universe, then average) must equal the MARGINAL sum (average each category's per-universe contribution
SEPARATELY, then sum). With the SAME player-goal cache for both paths the two are arithmetically identical.

SCOPE: this validates the decomposition (the per-category means sum to the joint mean), NOT scorer
correctness — both paths share the same scoring kernels, so equality holds by linearity regardless of
whether the kernels are right. SCORER correctness is pinned independently in ``test_universe_scorer.py``
(hand-computed expected totals for all four categories + orientation). We also report the per-category
breakdown and check the verified by-category EV ordering (match >> standings >> topscorer) as a diagnostic.
"""

from __future__ import annotations

import numpy as np
import pytest
from scorito_contracts import Phase
from scorito_jointopt import (
    additive_expected_points_from_sample,
    ev_recovery_report,
    precompute_player_goals,
    score_entry_over_sample,
)
from scorito_jointopt.service import fixture_geometry


def _geom(draw):
    return fixture_geometry(draw, Phase.GROUP)


def test_joint_mean_equals_additive_decomposition(
    ev_entry, universes, rules, draw, team_shares, tiebreakers
) -> None:
    """mean_k score(...) == sum of the four per-category means (exact, to float noise). Decomposition."""
    orientation, group_of_match, group_teams = _geom(draw)
    pg_cache = precompute_player_goals(universes, team_shares, seed=0, crn=True)

    report = ev_recovery_report(
        ev_entry,
        universes,
        rules,
        fixture_orientation=orientation,
        group_of_match=group_of_match,
        group_teams=group_teams,
        team_shares=team_shares,
        player_goals_cache=pg_cache,
        seed=0,
        crn=True,
        tiebreakers=tiebreakers,
    )
    # The two computations of the same expectation must agree to float-accumulation noise.
    assert report["abs_diff"] == pytest.approx(0.0, abs=1e-6)
    # The additive total reconstructs from the four components.
    recon = report["match"] + report["standings"] + report["topscorer"] + report["champion"]
    assert recon == pytest.approx(report["additive_total"], abs=1e-9)
    # And the joint mean lies well within a few SE of the additive total (it IS the additive total here).
    assert abs(report["joint_mean"] - report["additive_total"]) <= 3 * max(report["joint_se"], 1e-9)


def test_additive_total_matches_direct_mean(
    ev_entry, universes, rules, draw, team_shares, tiebreakers
) -> None:
    """``additive_expected_points_from_sample`` == ``mean(score_entry_over_sample)`` (one source of truth)."""
    orientation, group_of_match, group_teams = _geom(draw)
    pg_cache = precompute_player_goals(universes, team_shares, seed=0, crn=True)

    s_e = score_entry_over_sample(
        ev_entry,
        universes,
        rules,
        fixture_orientation=orientation,
        group_of_match=group_of_match,
        group_teams=group_teams,
        team_shares=team_shares,
        seed=0,
        crn=True,
        tiebreakers=tiebreakers,
        player_goals_cache=pg_cache,
    )
    additive = additive_expected_points_from_sample(
        ev_entry,
        universes,
        rules,
        fixture_orientation=orientation,
        group_of_match=group_of_match,
        group_teams=group_teams,
        player_goals_cache=pg_cache,
        tiebreakers=tiebreakers,
    )
    assert float(np.mean(s_e)) == pytest.approx(additive, abs=1e-6)


def test_per_category_means_nonnegative_and_ordered(
    ev_entry, universes, rules, draw, team_shares, tiebreakers
) -> None:
    """Each category EV is finite and non-negative; match EV dominates (the verified separation profile)."""
    orientation, group_of_match, group_teams = _geom(draw)
    pg_cache = precompute_player_goals(universes, team_shares, seed=0, crn=True)
    report = ev_recovery_report(
        ev_entry,
        universes,
        rules,
        fixture_orientation=orientation,
        group_of_match=group_of_match,
        group_teams=group_teams,
        team_shares=team_shares,
        player_goals_cache=pg_cache,
        seed=0,
        crn=True,
        tiebreakers=tiebreakers,
    )
    for key in ("match", "standings", "topscorer", "champion"):
        assert report[key] >= 0.0
        assert np.isfinite(report[key])
    # Match EV is the largest single component (verified: match 1424 >> the rest).
    assert report["match"] > report["standings"]
    assert report["match"] > report["topscorer"]
    assert report["match"] > report["champion"]
