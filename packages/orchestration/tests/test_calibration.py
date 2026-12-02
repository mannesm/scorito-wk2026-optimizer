"""rating_scale calibration: pick the bracket-sim scale matching the de-vigged champion futures.

Offline + deterministic: we build a tiny synthetic 48-team format simulator + a matching FixtureDraw /
grids, then check that calibrate_rating_scale chooses a HIGHER scale for a SHARP market (favorites very
likely) than for a FLAT one (a higher scale sharpens the sim's champion marginal toward the favorites).
"""

from __future__ import annotations

import pytest
from scorito_contracts import FixtureDraw, GridSource, Match, Phase, ScoreGrid, TeamRef
from scorito_orchestration.strengths import (
    calibrate_rating_scale,
    divergence_sim_vs_market,
)
from scorito_tournament import MonteCarloTournament
from scorito_tournament.format_2026 import (
    GROUP_LETTERS,
    ThirdsSlotting,
    TournamentFormat,
    _default_r32_slots,
)

TIEBREAKERS = (
    "h2h_points",
    "h2h_goal_difference",
    "h2h_goals_scored",
    "reapply_h2h_among_still_tied",
    "overall_goal_difference",
    "overall_goals_scored",
    "fifa_ranking",
)


def _team(name: str) -> TeamRef:
    return TeamRef(iso3=name, display=name, martj42_name=name)


def _synthetic_draw() -> tuple[FixtureDraw, list[ScoreGrid]]:
    """48 teams 'A1'..'L4'. 'A1' is a strong favorite (big positive supremacy in its group games);
    the rest are roughly even. martj42_name == the team token so it lines up with the sim."""
    groups: dict[str, tuple[TeamRef, ...]] = {}
    matches: list[Match] = []
    grids: list[ScoreGrid] = []
    from datetime import UTC, datetime

    ko = datetime(2026, 6, 14, 18, 0, tzinfo=UTC)
    for letter in GROUP_LETTERS:
        teams = [_team(f"{letter}{i}") for i in range(1, 5)]
        groups[letter] = tuple(teams)
        # one round-robin-ish pair of matches per group is enough to give every team a supremacy value
        pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
        for k, (i, j) in enumerate(pairs):
            mid = f"G_{letter}_{k}"
            home, away = teams[i], teams[j]
            matches.append(
                Match(
                    match_id=mid,
                    phase=Phase.GROUP,
                    group=letter,
                    home=home,
                    away=away,
                    kickoff_utc=ko,
                    neutral=True,
                )
            )
            # A1 dominates; everyone else ~even (small lambdas, near-zero supremacy)
            if home.martj42_name == "A1":
                lam_h, lam_a = 3.0, 0.4
            elif away.martj42_name == "A1":
                lam_h, lam_a = 0.4, 3.0
            else:
                lam_h, lam_a = 1.3, 1.2
            grids.append(
                ScoreGrid(
                    match_id=mid,
                    max_goals=0,
                    matrix=((1.0,),),
                    lambda_home=lam_h,
                    lambda_away=lam_a,
                    rho=-0.13,
                    source=GridSource.MARKET,
                )
            )
    return FixtureDraw(matches=tuple(matches), groups=groups), grids


def _simulator() -> MonteCarloTournament:
    group_teams = {letter: tuple(f"{letter}{i}" for i in range(1, 5)) for letter in GROUP_LETTERS}
    fmt = TournamentFormat(
        groups=group_teams,
        hosts={},
        deadline_utc="2026-06-11T19:00:00+00:00",
        r32_slots=_default_r32_slots(),
        thirds_slotting=ThirdsSlotting(
            slot_group_letters=tuple(GROUP_LETTERS[:8]), table={}, provisional=True
        ),
    )
    return MonteCarloTournament(fmt, TIEBREAKERS, rho=-0.13)


def test_calibrate_returns_a_candidate_and_scores() -> None:
    draw, grids = _synthetic_draw()
    sim = _simulator()
    # a SHARP market: A1 nearly certain champion
    sharp = {f"{c}{i}": 0.001 for c in GROUP_LETTERS for i in range(1, 5)}
    sharp["A1"] = 0.6
    best, scores = calibrate_rating_scale(
        draw, grids, sharp, candidates=(0.25, 0.5, 1.0), n_sims=800, seed=7, simulator=sim
    )
    assert best in (0.25, 0.5, 1.0)
    assert set(scores) == {0.25, 0.5, 1.0}
    assert all(v >= 0.0 for v in scores.values())  # KL is non-negative


@pytest.mark.slow
def test_sharper_market_prefers_higher_scale() -> None:
    draw, grids = _synthetic_draw()
    sim = _simulator()
    cands = (0.25, 0.5, 1.0, 1.5)
    sharp = {f"{c}{i}": 0.0005 for c in GROUP_LETTERS for i in range(1, 5)}
    sharp["A1"] = 0.7  # very sharp -> needs a high scale to reproduce
    flat = {f"{c}{i}": 1.0 / 48 for c in GROUP_LETTERS for i in range(1, 5)}  # ~uniform
    best_sharp, _ = calibrate_rating_scale(
        draw, grids, sharp, candidates=cands, n_sims=1500, seed=11, simulator=sim
    )
    best_flat, _ = calibrate_rating_scale(
        draw, grids, flat, candidates=cands, n_sims=1500, seed=11, simulator=sim
    )
    # a sharper market wants at least as much sharpening (higher scale) as a flat one
    assert best_sharp >= best_flat


def test_divergence_is_finite_and_nonnegative() -> None:
    draw, grids = _synthetic_draw()
    sim = _simulator()
    futures = {f"{c}{i}": 0.001 for c in GROUP_LETTERS for i in range(1, 5)}
    futures["A1"] = 0.6
    kl = divergence_sim_vs_market(
        draw, grids, futures, rating_scale=0.5, n_sims=800, seed=3, simulator=sim
    )
    assert kl >= 0.0


def test_calibrate_rejects_empty() -> None:
    draw, grids = _synthetic_draw()
    with pytest.raises(ValueError, match="empty market futures"):
        calibrate_rating_scale(draw, grids, {}, simulator=_simulator())
    with pytest.raises(ValueError, match="candidate"):
        calibrate_rating_scale(draw, grids, {"A1": 1.0}, candidates=(), simulator=_simulator())
