"""Field model: focal inflation tilts opponent champion / draw / decisive-score / topscorer frequencies."""

from __future__ import annotations

import numpy as np
import pytest
from scorito_contracts import Phase
from scorito_jointopt import FieldModel, FocalInflationField, MarketField, MixedField
from scorito_jointopt.objective_fn import j_p_win
from scorito_jointopt.service import fixture_geometry, score_field
from scorito_jointopt.types import FocalInflationConfig, MixedFieldConfig
from scorito_jointopt.universe_scorer import (
    precompute_player_goals,
    score_entry_over_sample,
)


def _champion_freq(opponents, key: str) -> float:
    return float(np.mean([o.champion.team.iso3 == key for o in opponents]))


def _draw_freq(opponents) -> float:
    n_picks = 0
    n_draws = 0
    for o in opponents:
        for h, a in o.scorelines.values():
            n_picks += 1
            if h == a:
                n_draws += 1
    return n_draws / max(n_picks, 1)


def _decisive_freq(opponents, decisive: set[tuple[int, int]]) -> float:
    n_picks = 0
    n_dec = 0
    for o in opponents:
        for pick in o.scorelines.values():
            n_picks += 1
            if pick in decisive:
                n_dec += 1
    return n_dec / max(n_picks, 1)


def _topscorer_freq(opponents, key: str) -> float:
    n = 0
    hits = 0
    for o in opponents:
        for tp in o.topscorers:
            n += 1
            if tp.player.player_id == key:
                hits += 1
    return hits / max(n, 1)


def test_focal_field_over_picks_favourite_champion(
    rules, draw, grids, champion_probs, topscorer_e_goals
) -> None:
    focal = FocalInflationField(rules, FocalInflationConfig())
    market = MarketField(rules)
    n = 400
    focal_opps = focal.sample(
        n, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(1),
    )
    market_opps = market.sample(
        n, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(1),
    )
    # 'A1' is the market favourite -> focal inflation over-picks it vs the market null.
    assert _champion_freq(focal_opps, "A1") > _champion_freq(market_opps, "A1")


def test_focal_field_over_picks_draws_and_decisive(
    rules, draw, grids, champion_probs, topscorer_e_goals
) -> None:
    config = FocalInflationConfig()
    focal = FocalInflationField(rules, config)
    market = MarketField(rules)
    n = 300
    fk = focal.sample(
        n, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(2),
    )
    mk = market.sample(
        n, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(2),
    )
    assert _draw_freq(fk) > _draw_freq(mk)
    decisive = set(config.decisive_scores) | {(a, h) for (h, a) in config.decisive_scores}
    assert _decisive_freq(fk, decisive) > _decisive_freq(mk, decisive)


def test_focal_field_over_picks_top_topscorer(
    rules, draw, grids, champion_probs, topscorer_e_goals
) -> None:
    focal = FocalInflationField(rules, FocalInflationConfig())
    market = MarketField(rules)
    n = 400
    top_key = max(topscorer_e_goals, key=lambda k: topscorer_e_goals[k])
    fk = focal.sample(
        n, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(3),
    )
    mk = market.sample(
        n, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(3),
    )
    assert _topscorer_freq(fk, top_key) > _topscorer_freq(mk, top_key)


def test_kappa_zero_recovers_market(rules, draw, grids, champion_probs, topscorer_e_goals) -> None:
    """A FocalInflationField with all kappa=0 samples identically to the MarketField (same rng)."""
    zero = FocalInflationConfig(
        kappa_champion=0.0, kappa_draw=0.0, kappa_decisive=0.0, kappa_topscorer=0.0
    )
    focal0 = FocalInflationField(rules, zero)
    market = MarketField(rules)
    args = dict(
        draw=draw, grids=grids, champion_probs=champion_probs, topscorer_e_goals=topscorer_e_goals
    )
    a = focal0.sample(50, rng=np.random.default_rng(5), **args)
    b = market.sample(50, rng=np.random.default_rng(5), **args)
    assert [o.champion.team.iso3 for o in a] == [o.champion.team.iso3 for o in b]
    assert [o.scorelines for o in a] == [o.scorelines for o in b]


def test_opponents_are_full_entries(rules, draw, grids, champion_probs, topscorer_e_goals) -> None:
    """Each opponent is a full EntryCandidate: 72 group scorelines + the rules-required topscorer count."""
    field = FocalInflationField(rules, FocalInflationConfig())
    opps = field.sample(
        5, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(9),
    )
    from scorito_contracts import Phase

    count = rules.topscorer_count(Phase.GROUP)
    for o in opps:
        assert len(o.scorelines) == 72
        assert len(o.topscorers) == count
        assert o.champion is not None


def test_champion_ownership_tilts(rules, champion_probs) -> None:
    """champion_ownership boosts the favourite's share above its market probability under focal inflation."""
    focal = FocalInflationField(rules, FocalInflationConfig())
    own = focal.champion_ownership(champion_probs)
    assert own["A1"] > champion_probs["A1"]
    assert sum(own.values()) == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------- MixedField (realistic field)


def _mean_scores(opponents, *, universes, rules, draw, team_shares, tiebreakers, pg) -> np.ndarray:
    """Mean-over-universes score per opponent (a vector of length n_opponents)."""
    orientation, gom, gt = fixture_geometry(draw, Phase.GROUP)
    fs = score_field(
        opponents, universes, rules, fixture_orientation=orientation, group_of_match=gom,
        group_teams=gt, team_shares=team_shares, player_goals_cache=pg, seed=0, crn=True,
        tiebreakers=tiebreakers,
    )
    return fs.mean(axis=1)


def test_mixedfield_is_a_fieldmodel(rules) -> None:
    """MixedField satisfies the runtime-checkable FieldModel Protocol (sample + champion_ownership)."""
    assert isinstance(MixedField(rules), FieldModel)


def test_sharp_opponent_outscores_focal_opponent(
    rules, draw, grids, champion_probs, topscorer_e_goals, universes, team_shares, tiebreakers
) -> None:
    """A SHARP (near-EV-argmax) opponent's expected score is MATERIALLY higher than a focal opponent's.

    This is the field-realism core: the focal/casual tail draws picks from the tilted market and so scores
    well BELOW the EV-argmax, while a sharp opponent plays the chalk. A field of sharp opponents is harder.
    """
    pg = precompute_player_goals(universes, team_shares, seed=0, crn=True)
    all_sharp = MixedField(rules, MixedFieldConfig(sharp_fraction=1.0))
    all_focal = FocalInflationField(rules, FocalInflationConfig())
    rng = np.random.default_rng(7)
    sharp_opps = all_sharp.sample(
        40, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=rng,
    )
    focal_opps = all_focal.sample(
        40, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(7),
    )
    sharp_mean = float(
        _mean_scores(sharp_opps, universes=universes, rules=rules, draw=draw,
                     team_shares=team_shares, tiebreakers=tiebreakers, pg=pg).mean()
    )
    focal_mean = float(
        _mean_scores(focal_opps, universes=universes, rules=rules, draw=draw,
                     team_shares=team_shares, tiebreakers=tiebreakers, pg=pg).mean()
    )
    # Materially higher: the sharp cohort scores well above the focal draws (not a noise-band difference).
    assert sharp_mean > focal_mean * 1.05


@pytest.mark.slow
def test_pwin_lower_against_mixed_than_focal(
    ev_entry, rules, draw, grids, champion_probs, topscorer_e_goals, universes, team_shares, tiebreakers
) -> None:
    """For the SAME entry, p_win against a MixedField is LOWER than against an all-focal field — the fix.

    The all-focal field is too easy (inflated p_win); injecting sharp opponents makes the field harder, so
    our near-optimal EV entry's p_win drops. This is the realism correction the live build needed.
    """
    orientation, gom, gt = fixture_geometry(draw, Phase.GROUP)
    pg = precompute_player_goals(universes, team_shares, seed=0, crn=True)
    s_e = score_entry_over_sample(
        ev_entry, universes, rules, fixture_orientation=orientation, group_of_match=gom,
        group_teams=gt, team_shares=team_shares, seed=0, crn=True, tiebreakers=tiebreakers,
        player_goals_cache=pg,
    )

    n = 120

    def pwin_against(field) -> float:
        opps = field.sample(
            n, draw=draw, grids=grids, champion_probs=champion_probs,
            topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(11),
        )
        fs = score_field(
            opps, universes, rules, fixture_orientation=orientation, group_of_match=gom,
            group_teams=gt, team_shares=team_shares, player_goals_cache=pg, seed=0, crn=True,
            tiebreakers=tiebreakers,
        )
        return j_p_win(s_e, fs).value

    pwin_focal = pwin_against(FocalInflationField(rules, FocalInflationConfig()))
    pwin_mid = pwin_against(MixedField(rules, MixedFieldConfig(sharp_fraction=0.4)))
    pwin_mixed = pwin_against(MixedField(rules, MixedFieldConfig(sharp_fraction=0.7)))
    # The realism fix: injecting sharp opponents monotonically HARDENS the field, lowering our p_win.
    assert pwin_mixed <= pwin_mid < pwin_focal
    # surface the numbers for the report
    print(f"\np_win vs FocalInflationField (all-focal):     {pwin_focal:.4f}")
    print(f"p_win vs MixedField (sharp_fraction=0.4):     {pwin_mid:.4f}")
    print(f"p_win vs MixedField (sharp_fraction=0.7):     {pwin_mixed:.4f}")


def test_sharp_fraction_zero_recovers_focal(
    rules, draw, grids, champion_probs, topscorer_e_goals
) -> None:
    """sharp_fraction=0 -> all-focal: MixedField samples identically to a FocalInflationField (same rng)."""
    focal_cfg = FocalInflationConfig()
    mixed0 = MixedField(rules, MixedFieldConfig(sharp_fraction=0.0, focal=focal_cfg))
    focal = FocalInflationField(rules, focal_cfg)
    args = dict(draw=draw, grids=grids, champion_probs=champion_probs, topscorer_e_goals=topscorer_e_goals)
    a = mixed0.sample(30, rng=np.random.default_rng(5), **args)
    b = focal.sample(30, rng=np.random.default_rng(5), **args)
    assert [o.champion.team.iso3 for o in a] == [o.champion.team.iso3 for o in b]
    assert [o.scorelines for o in a] == [o.scorelines for o in b]
    assert [o.topscorers for o in a] == [o.topscorers for o in b]


def test_sharp_fraction_one_is_all_sharp(
    rules, draw, grids, champion_probs, topscorer_e_goals
) -> None:
    """sharp_fraction=1 -> every opponent is the sharp slate: top champion + top-count topscorers."""
    mixed1 = MixedField(rules, MixedFieldConfig(sharp_fraction=1.0))
    opps = mixed1.sample(
        25, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(3),
    )
    top_champ = max(champion_probs, key=lambda k: champion_probs[k])
    count = rules.topscorer_count(Phase.GROUP)
    top_ts = set(
        sorted(topscorer_e_goals, key=lambda k: topscorer_e_goals[k], reverse=True)[:count]
    )
    assert len(opps) == 25
    for o in opps:
        assert len(o.scorelines) == 72
        assert o.champion.team.iso3 == top_champ  # every sharp opponent backs the favourite
        assert {tp.player.player_id for tp in o.topscorers} == top_ts  # top-count topscorers by E[goals]


def test_mixedfield_determinism(rules, draw, grids, champion_probs, topscorer_e_goals) -> None:
    """Same seed + config -> identical MixedField sample (scorelines + champion + topscorers)."""
    cfg = MixedFieldConfig(sharp_fraction=0.7)
    args = dict(draw=draw, grids=grids, champion_probs=champion_probs, topscorer_e_goals=topscorer_e_goals)
    a = MixedField(rules, cfg).sample(50, rng=np.random.default_rng(42), **args)
    b = MixedField(rules, cfg).sample(50, rng=np.random.default_rng(42), **args)
    assert [o.scorelines for o in a] == [o.scorelines for o in b]
    assert [o.champion.team.iso3 for o in a] == [o.champion.team.iso3 for o in b]
    assert [tuple(tp.player.player_id for tp in o.topscorers) for o in a] == [
        tuple(tp.player.player_id for tp in o.topscorers) for o in b
    ]


def test_mixedfield_composition_counts(rules, draw, grids, champion_probs, topscorer_e_goals) -> None:
    """The mix is round(sharp_fraction·n) sharp + the rest focal, totaling n_opponents."""
    mixed = MixedField(rules, MixedFieldConfig(sharp_fraction=0.7))
    opps = mixed.sample(
        100, draw=draw, grids=grids, champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals, rng=np.random.default_rng(1),
    )
    assert len(opps) == 100
    top_champ = max(champion_probs, key=lambda k: champion_probs[k])
    n_back_favourite = sum(1 for o in opps if o.champion.team.iso3 == top_champ)
    # >= the 70 sharp opponents back the favourite (focal may add a few more), never fewer than that.
    assert n_back_favourite >= 70
