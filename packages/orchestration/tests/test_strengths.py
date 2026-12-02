"""Team-strength derivation: a market-dominant team ranks above a weak one (correct orientation)."""

from __future__ import annotations

import pytest
from scorito_orchestration.strengths import (
    attack_e_goals_by_iso3,
    team_strengths_from_grids,
    team_xg_context_by_iso3,
)


def _rating(s) -> float:  # noqa: ANN001
    return s.attack - s.defence  # from_rating maps rating -> attack=r/2, defence=-r/2


def test_dominant_team_outranks_weak_team(b) -> None:  # noqa: ANN001
    # 1 group of 4; STRONG scores a lot/concedes little, WEAK the reverse.
    strong = b.team("STR", "Strong")
    weak = b.team("WEA", "Weak")
    a = b.team("AAA", "Ayy")
    c = b.team("CCC", "Cee")
    teams = (strong, weak, a, c)
    fx = b.FixtureDraw(
        matches=(
            b.match("m1", "A", strong, a),
            b.match("m2", "A", strong, c),
            b.match("m3", "A", a, weak),
            b.match("m4", "A", c, weak),
        ),
        groups={"A": teams},
    )
    grids = [
        b.lam_grid("m1", 2.6, 0.5),  # strong (home) crushes a
        b.lam_grid("m2", 2.4, 0.6),  # strong crushes c
        b.lam_grid("m3", 1.2, 0.4),  # a beats weak (weak away, concedes)
        b.lam_grid("m4", 1.3, 0.4),  # c beats weak
    ]
    strengths = team_strengths_from_grids(fx, grids)
    assert set(strengths) == {"Strong", "Weak", "Ayy", "Cee"}  # keyed by martj42_name
    assert _rating(strengths["Strong"]) > _rating(strengths["Ayy"]) > _rating(strengths["Weak"])


def test_scale_shrinks_ratings(b) -> None:  # noqa: ANN001
    strong = b.team("STR", "Strong")
    weak = b.team("WEA", "Weak")
    fx = b.FixtureDraw(matches=(b.match("m1", "A", strong, weak),), groups={"A": (strong, weak)})
    grids = [b.lam_grid("m1", 3.0, 0.5)]
    full = team_strengths_from_grids(fx, grids, rating_scale=1.0)
    half = team_strengths_from_grids(fx, grids, rating_scale=0.5)
    assert abs(_rating(half["Strong"])) < abs(_rating(full["Strong"]))  # scale dampens extremes


def test_attack_e_goals_by_iso3_keys_and_means(b) -> None:  # noqa: ANN001
    """Per-team ATTACKING expected goals (own lambda), keyed by iso3, averaged over the team's grids.

    Distinct from supremacy: this keeps only the team's OWN attack (lambda_home for home, lambda_away
    for away). A strong attack ranks above a weak one — the input the per-team pen-rate scales on.
    """
    strong = b.team("ESP", "Spain")
    weak = b.team("TUN", "Tunisia")
    a = b.team("AAA", "Ayy")
    c = b.team("CCC", "Cee")
    fx = b.FixtureDraw(
        matches=(
            b.match("m1", "A", strong, a),
            b.match("m2", "A", strong, c),
            b.match("m3", "A", a, weak),
            b.match("m4", "A", c, weak),
        ),
        groups={"A": (strong, weak, a, c)},
    )
    grids = [
        b.lam_grid("m1", 2.6, 0.5),  # ESP home attack 2.6
        b.lam_grid("m2", 2.4, 0.6),  # ESP home attack 2.4
        b.lam_grid("m3", 1.2, 0.4),  # TUN away attack 0.4
        b.lam_grid("m4", 1.3, 0.4),  # TUN away attack 0.4
    ]
    atk = attack_e_goals_by_iso3(fx, grids)
    assert atk["ESP"] == pytest.approx((2.6 + 2.4) / 2)  # mean of ESP's own home lambdas
    assert atk["TUN"] == pytest.approx((0.4 + 0.4) / 2)  # mean of TUN's own away lambdas
    assert atk["ESP"] > atk["TUN"]  # strong attack > weak attack (drives the per-team pen rate)


def test_team_xg_context_by_iso3_aligned_and_total(b) -> None:  # noqa: ANN001
    """TeamXGContext: per-booked-match team xG ALIGNED to the snapshot list + total over ALL matches.

    GER has a scorer book ONLY for its easy opener m1 (GER xG 2.97 vs Curacao); m2/m3 (tougher) have
    no book. So GER's snapshot list = [m1], and the aligned team xG = (2.97,). xg_total = GER's xG over
    all 3 matches (2.97 + 1.0 + 1.1 = 5.07). The aggregator divides the player's m1 lambda by 2.97 and
    scales to 5.07 -> share, not the "3x Curacao" extrapolation. A team absent from snapshots is omitted.
    """
    ger = b.team("GER", "Germany")
    cur = b.team("CUR", "Curacao")
    nor = b.team("NOR", "Norway")
    den = b.team("DEN", "Denmark")
    fx = b.FixtureDraw(
        matches=(
            b.match("m1", "A", ger, cur),  # GER easy opener (booked)
            b.match("m2", "A", nor, ger),  # GER tougher (no book)
            b.match("m3", "A", ger, den),  # GER tougher (no book)
        ),
        groups={"A": (ger, cur, nor, den)},
    )
    grids = [
        b.lam_grid("m1", 2.97, 0.3),  # GER home xG 2.97 vs Curacao 0.3
        b.lam_grid("m2", 0.9, 1.0),   # GER away xG 1.0
        b.lam_grid("m3", 1.1, 0.8),   # GER home xG 1.1
    ]
    # only m1 has a scorer book (event id "ev1" -> match m1); GER + CUR both get that snapshot.
    snap = b.h2h_snapshot("ev1", "Germany", "Curacao", home_odds=1.3, draw_odds=5.0, away_odds=9.0)
    snaps_by_team = {"GER": [snap], "CUR": [snap]}
    ev_to_m = {"ev1": fx.matches[0]}

    ctx = team_xg_context_by_iso3(fx, grids, snaps_by_team, ev_to_m)
    # GER: aligned xG for its one booked match = its home xG in m1 (2.97); total over all 3 matches
    assert ctx["GER"].xg_by_snapshot_index == pytest.approx((2.97,))
    assert ctx["GER"].xg_total == pytest.approx(2.97 + 1.0 + 1.1)
    # the share scale (total / matched) stays well under e_matches=3 -> deflates "3x Curacao"
    assert ctx["GER"].xg_total / ctx["GER"].xg_by_snapshot_index[0] < 3.0
    # CUR: its aligned xG in m1 is the AWAY side (0.3); CUR's only match here is m1 -> total 0.3
    assert ctx["CUR"].xg_by_snapshot_index == pytest.approx((0.3,))
    assert ctx["CUR"].xg_total == pytest.approx(0.3)
    # teams with no scorer book are absent (provider then has no team_xg for them -> prior path)
    assert "NOR" not in ctx
    assert "DEN" not in ctx
