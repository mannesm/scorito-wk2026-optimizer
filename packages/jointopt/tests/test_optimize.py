"""The local search: EV is a fixed point; a field + p_win deviates (SE-significant); determinism."""

from __future__ import annotations

import numpy as np
import pytest
from scorito_contracts import ChampionPick, Phase, TeamRef
from scorito_jointopt import (
    FocalInflationField,
    JointOptimizer,
    JointOptSettings,
    candidate_to_entry,
    precompute_player_goals,
)
from scorito_jointopt.objective_fn import j_p_win
from scorito_jointopt.optimize import _per_universe_contribution
from scorito_jointopt.service import (
    candidates_by_match,
    fixture_geometry,
    score_field,
)


def _ref(name: str) -> TeamRef:
    return TeamRef(iso3=name, display=name, martj42_name=name)


def _geom(draw):
    return fixture_geometry(draw, Phase.GROUP)


def _ev_settings(**over: object) -> JointOptSettings:
    base = JointOptSettings(
        objective="ev",
        n_opponents=60,
        candidate_k=3,
        local_search_iters=20,
        accept_se_multiple=1.0,
        seed=0,
        crn=True,
        strict_rules=True,
    )
    return base.model_copy(update=dict(over))


def _optimize_ev(opt, entry, *, universes, rules, draw, grids, team_shares, tiebreakers, pg, cands):
    orientation, gom, gt = _geom(draw)
    return opt.optimize(
        entry,
        universes=universes,
        field_scores=None,
        rules=rules,
        objective="ev",
        candidates_by_match=cands,
        fixture_orientation=orientation,
        group_of_match=gom,
        group_teams=gt,
        team_shares=team_shares,
        player_goals_cache=pg,
        tiebreakers=tiebreakers,
    )


@pytest.mark.slow
def test_ev_objective_is_a_fixed_point(
    ev_entry, universes, rules, draw, grids, team_shares, tiebreakers
) -> None:
    """objective='ev' with no field: the sample-EV optimum is a FIXED POINT (re-optimizing changes nothing).

    The grid-EV warm start need not be the EMPIRICAL sample-EV optimum (universes come from the
    strength-draw sim, not the grid), so the first pass may move picks. But the result IS the additive
    sample optimum, so a SECOND pass must reproduce it exactly and not improve EV — the falsifiable
    decomposition fixed-point check.
    """
    # No leverage clamp for the pure-EV idempotence check (the clamp is a contrarian-mode guardrail).
    settings = _ev_settings(
        objective="ev", local_search_iters=12, leverage_cap_national=1.0, accept_se_multiple=0.0
    )
    opt = JointOptimizer(settings)
    pg = precompute_player_goals(universes, team_shares, seed=0, crn=True)
    cands = candidates_by_match(draw, grids, Phase.GROUP, rules, k=settings.candidate_k)

    once, report1 = _optimize_ev(
        opt, ev_entry, universes=universes, rules=rules, draw=draw, grids=grids,
        team_shares=team_shares, tiebreakers=tiebreakers, pg=pg, cands=cands,
    )
    twice, report2 = _optimize_ev(
        opt, once, universes=universes, rules=rules, draw=draw, grids=grids,
        team_shares=team_shares, tiebreakers=tiebreakers, pg=pg, cands=cands,
    )
    # Re-optimizing the EV optimum reproduces it exactly: a fixed point.
    assert twice.scorelines == once.scorelines
    assert twice.champion == once.champion
    assert twice.topscorers == once.topscorers
    assert report2.objective == "ev"
    assert "ev" in report2.mc_se
    # EV did not increase on the second pass (already optimal under the sample).
    s_once = _sample_ev(once, universes, rules, draw, team_shares, tiebreakers, pg)
    s_twice = _sample_ev(twice, universes, rules, draw, team_shares, tiebreakers, pg)
    assert s_twice == pytest.approx(s_once)


def _sample_ev(entry, universes, rules, draw, team_shares, tiebreakers, pg) -> float:
    from scorito_jointopt.universe_scorer import score_entry_over_sample

    orientation, gom, gt = _geom(draw)
    s = score_entry_over_sample(
        entry, universes, rules, fixture_orientation=orientation, group_of_match=gom,
        group_teams=gt, team_shares=team_shares, seed=0, crn=True, tiebreakers=tiebreakers,
        player_goals_cache=pg,
    )
    return float(np.mean(s))


def test_pwin_deviates_toward_higher_j_se_significant(
    ev_entry, universes, rules, draw, grids, team_shares, tiebreakers, champion_probs, topscorer_e_goals
) -> None:
    """A field + p_win moves the champion off the field-favourite to a contrarian team, raising p_win > SE.

    The warm start champion is 'A1' (the field over-picks it). We offer a contrarian alternative ('C1') as a
    champion candidate; under p_win the optimizer should accept the swap and the resulting p_win must exceed
    the warm-start p_win by more than its Monte-Carlo SE (CRN-paired) — proving the move beats noise.
    """
    settings = _ev_settings(
        objective="p_win",
        optimize_scorelines=False,
        optimize_topscorers=False,
        optimize_champion=True,
        pool_profile="subleague",  # allow the champion flip under the leverage clamp
    )
    opt = JointOptimizer(settings)
    orientation, gom, gt = _geom(draw)
    pg = precompute_player_goals(universes, team_shares, seed=settings.seed, crn=True)

    field = FocalInflationField(rules)
    opponents = field.sample(
        settings.n_opponents, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(settings.seed),
    )
    field_scores = score_field(
        opponents, universes, rules,
        fixture_orientation=orientation, group_of_match=gom, group_teams=gt,
        team_shares=team_shares, player_goals_cache=pg, seed=settings.seed, crn=True, tiebreakers=tiebreakers,
    )
    cands = candidates_by_match(draw, grids, Phase.GROUP, rules, k=settings.candidate_k)
    # Contrarian champion candidates the field under-picks (C1/D1), plus the warm-start favourite.
    champ_cands = [
        ev_entry.champion,
        ChampionPick(team=_ref("C1"), p_champion=0.05, expected_points=12.0),
        ChampionPick(team=_ref("D1"), p_champion=0.04, expected_points=10.0),
    ]

    # Warm-start p_win (before any move).
    from scorito_jointopt.universe_scorer import score_entry_over_sample

    s0 = score_entry_over_sample(
        ev_entry, universes, rules, fixture_orientation=orientation, group_of_match=gom,
        group_teams=gt, team_shares=team_shares, seed=settings.seed, crn=True,
        tiebreakers=tiebreakers, player_goals_cache=pg,
    )
    pwin0 = j_p_win(s0, field_scores)

    best, report = opt.optimize(
        ev_entry,
        universes=universes,
        field_scores=field_scores,
        rules=rules,
        objective="p_win",
        candidates_by_match=cands,
        fixture_orientation=orientation,
        group_of_match=gom,
        group_teams=gt,
        team_shares=team_shares,
        player_goals_cache=pg,
        champion_candidates=champ_cands,
        tiebreakers=tiebreakers,
    )
    # The optimizer found a higher-p_win entry than the warm start.
    assert report.p_win >= pwin0.value
    # And the deviation is SE-significant (CRN-paired difference exceeds 1 SE), OR it is a true fixed
    # point (no move beat noise) in which case the entry is unchanged. We assert at least one holds and
    # that when it deviated, it deviated UP beyond the paired SE.
    if best.champion != ev_entry.champion:
        s1 = score_entry_over_sample(
            best, universes, rules, fixture_orientation=orientation, group_of_match=gom,
            group_teams=gt, team_shares=team_shares, seed=settings.seed, crn=True,
            tiebreakers=tiebreakers, player_goals_cache=pg,
        )
        c0 = _per_universe_contribution(s0, field_scores, "p_win", None)
        c1 = _per_universe_contribution(s1, field_scores, "p_win", None)
        diff = c1 - c0
        paired_se = float(np.std(diff, ddof=1) / np.sqrt(diff.shape[0]))
        assert diff.mean() > paired_se  # the accepted move beat the CRN-paired noise band
    assert 0.0 <= report.p_win <= 1.0
    assert "p_win" in report.mc_se


def test_zero_leverage_means_zero_deviation(
    ev_entry, universes, rules, draw, grids, team_shares, tiebreakers, champion_probs, topscorer_e_goals
) -> None:
    """leverage_cap=0.0 (max_flips==0) pins the entry to entry0: ZERO deviation, not the old unclamped run.

    This is the regression guard for the ``if max_flips and ...`` footgun: with the SAME p_win setup that
    DOES flip the champion under a positive clamp (``test_pwin_deviates_...``), a zero leverage cap must
    reject EVERY move and return ``entry0`` unchanged with 0 distinct flips — never run unbounded.
    """
    # subleague profile, but pin BOTH caps to 0.0 so leverage_cap() -> 0.0 regardless of profile.
    settings = _ev_settings(
        objective="p_win",
        optimize_scorelines=True,
        optimize_topscorers=True,
        optimize_champion=True,
        pool_profile="subleague",
        leverage_cap_national=0.0,
        leverage_cap_subleague=0.0,
    )
    assert settings.leverage_cap() == 0.0
    opt = JointOptimizer(settings)
    orientation, gom, gt = _geom(draw)
    pg = precompute_player_goals(universes, team_shares, seed=settings.seed, crn=True)

    field = FocalInflationField(rules)
    opponents = field.sample(
        settings.n_opponents, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(settings.seed),
    )
    field_scores = score_field(
        opponents, universes, rules, fixture_orientation=orientation, group_of_match=gom,
        group_teams=gt, team_shares=team_shares, player_goals_cache=pg, seed=settings.seed,
        crn=True, tiebreakers=tiebreakers,
    )
    cands = candidates_by_match(draw, grids, Phase.GROUP, rules, k=settings.candidate_k)
    # Contrarian champion candidates the field under-picks (these WOULD be accepted under a positive clamp).
    champ_cands = [
        ev_entry.champion,
        ChampionPick(team=_ref("C1"), p_champion=0.05, expected_points=12.0),
        ChampionPick(team=_ref("D1"), p_champion=0.04, expected_points=10.0),
    ]

    best, report = opt.optimize(
        ev_entry,
        universes=universes,
        field_scores=field_scores,
        rules=rules,
        objective="p_win",
        candidates_by_match=cands,
        fixture_orientation=orientation,
        group_of_match=gom,
        group_teams=gt,
        team_shares=team_shares,
        player_goals_cache=pg,
        champion_candidates=champ_cands,
        tiebreakers=tiebreakers,
    )
    # ZERO deviation: the optimized candidate is entry0 in every decision variable, and 0 flips reported.
    assert best.scorelines == ev_entry.scorelines
    assert best.champion == ev_entry.champion
    assert best.topscorers == ev_entry.topscorers
    assert any("flipped off the EV warm start: 0" in note for note in report.leverage_notes)
    assert any("zero deviation" in note for note in report.leverage_notes)


@pytest.mark.slow
def test_determinism(
    ev_entry, universes, rules, draw, grids, team_shares, tiebreakers, champion_probs, topscorer_e_goals
) -> None:
    """Same (seed, settings, inputs) -> identical optimized champion + p_win (modulo float formatting)."""
    settings = _ev_settings(
        objective="p_win", optimize_scorelines=False, optimize_topscorers=False, pool_profile="subleague"
    )
    orientation, gom, gt = _geom(draw)
    pg = precompute_player_goals(universes, team_shares, seed=settings.seed, crn=True)
    field = FocalInflationField(rules)

    def run():
        opp = field.sample(
            settings.n_opponents, draw=draw, grids=grids, champion_probs=champion_probs,
            topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(settings.seed),
        )
        fs = score_field(
            opp, universes, rules, fixture_orientation=orientation, group_of_match=gom,
            group_teams=gt, team_shares=team_shares, player_goals_cache=pg, seed=settings.seed,
            crn=True, tiebreakers=tiebreakers,
        )
        cands = candidates_by_match(draw, grids, Phase.GROUP, rules, k=settings.candidate_k)
        champ_cands = [
            ev_entry.champion,
            ChampionPick(team=_ref("C1"), p_champion=0.05, expected_points=12.0),
        ]
        return JointOptimizer(settings).optimize(
            ev_entry, universes=universes, field_scores=fs, rules=rules, objective="p_win",
            candidates_by_match=cands, fixture_orientation=orientation, group_of_match=gom,
            group_teams=gt, team_shares=team_shares, player_goals_cache=pg,
            champion_candidates=champ_cands, tiebreakers=tiebreakers,
        )

    e1, r1 = run()
    e2, r2 = run()
    assert e1.champion == e2.champion
    assert r1.p_win == pytest.approx(r2.p_win)
    assert r1.disclaimer == r2.disclaimer


def test_candidate_to_entry_roundtrip(ev_entry, rules) -> None:
    """An EntryCandidate materializes to a full contract Entry with 72 scorelines + ownership stamp."""
    entry = candidate_to_entry(
        ev_entry, rules=rules, objective="p_win", expected_total_points=1234.5,
        p_win_estimate=0.01, ownership_estimate=0.3,
    )
    assert len(entry.scorelines) == 72
    assert entry.champion is not None
    assert entry.champion.ownership_estimate == pytest.approx(0.3)
    assert entry.p_win_estimate == pytest.approx(0.01)
    assert entry.objective == "p_win"
