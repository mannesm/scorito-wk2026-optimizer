"""Common Random Numbers reduce the variance of a candidate-entry COMPARISON.

We model two *near-identical* candidate entries. Each entry is a roster of teams; its realized score
in a simulated tournament is the sum of how far each rostered team advanced (a phase-depth score:
GROUP=0 .. FINAL=5, +1 for champion). Entry A and entry B share an identical large roster and differ
in exactly ONE team (A holds ``swap_a``, B holds ``swap_b``).

Under CRN both entries are scored on the SAME sampled tournaments. The shared roster contributes an
identical (random) amount to both scores, so it cancels exactly in ``score_A - score_B`` — the
comparison noise collapses to just the two swapped teams. Under independent streams the shared roster
is scored on different tournaments for A and B, so its large random contribution does NOT cancel and
``Var(score_A - score_B)`` is much larger. This is the headline CRN variance-reduction acceptance
test (spec criterion 4).
"""

from __future__ import annotations

import numpy as np
import pytest
from scorito_contracts import Phase
from scorito_tournament import MonteCarloTournament, TeamStrength, TournamentFormat
from scorito_tournament.format_2026 import KO_PHASES
from scorito_tournament.simulate import child_rng, simulate_one

_PHASE_DEPTH = {p: i for i, p in enumerate((Phase.GROUP, *KO_PHASES))}  # GROUP=0..FINAL=5


def _depth_score(universe, roster: list[str]) -> int:
    s = 0
    for team in roster:
        s += _PHASE_DEPTH[universe.reached[team]]
        if universe.champion == team:
            s += 1
    return s


def _diff_estimate(
    sim: MonteCarloTournament,
    strengths: dict[str, TeamStrength],
    roster_a: list[str],
    roster_b: list[str],
    seed: int,
    n_sims: int,
    *,
    crn: bool,
) -> float:
    """Mean (score_A - score_B) over n_sims. CRN -> same universes; else -> independent streams."""
    if crn:
        total = 0
        for k in range(n_sims):
            rng = child_rng(seed, k, True)
            u = simulate_one(
                sim.fmt, strengths, sim.tiebreakers, rng, fifa_rank=sim.fifa_rank, rho=sim.rho
            )
            total += _depth_score(u, roster_a) - _depth_score(u, roster_b)
        return total / n_sims
    a = 0
    for k in range(n_sims):
        rng = child_rng(seed, k, False)
        u = simulate_one(sim.fmt, strengths, sim.tiebreakers, rng, fifa_rank=sim.fifa_rank, rho=sim.rho)
        a += _depth_score(u, roster_a)
    b = 0
    for k in range(n_sims):
        rng = child_rng(seed + 50_000, k, False)
        u = simulate_one(sim.fmt, strengths, sim.tiebreakers, rng, fifa_rank=sim.fifa_rank, rho=sim.rho)
        b += _depth_score(u, roster_b)
    return a / n_sims - b / n_sims


@pytest.mark.slow
def test_crn_reduces_comparison_variance(
    synthetic_format: TournamentFormat, tiebreakers: tuple[str, ...]
) -> None:
    teams = list(synthetic_format.all_teams())
    strengths = {t: TeamStrength.from_rating(0.0, sigma=0.2) for t in teams}
    # a large shared roster of strong teams gives the comparison a big common (cancellable) variance.
    shared = ["A1", "B1", "C1", "D1", "E1", "G1", "H1", "I1"]
    for strong in shared:
        strengths[strong] = TeamStrength.from_rating(1.5, sigma=0.2)
    # the swapped picks are two WEAK teams: tiny depth variance, so the residual (uncancellable) part
    # of the comparison is small -> under CRN the comparison variance collapses (the shared strong
    # roster cancels exactly), while under independent streams the shared roster's large variance
    # remains. This mirrors the real case: entries differ in one pick out of many shared picks.
    sim = MonteCarloTournament(synthetic_format, tiebreakers, rho=-0.13)

    # the swapped picks are very weak -> they almost never advance, so the residual (uncancellable)
    # variance is near-zero; the comparison is dominated by the shared strong roster.
    strengths["A4"] = TeamStrength.from_rating(-3.0, sigma=0.05)
    strengths["B4"] = TeamStrength.from_rating(-3.0, sigma=0.05)
    roster_a = shared + ["A4"]
    roster_b = shared + ["B4"]  # entries differ in exactly one (near-zero-depth) team

    n_sims = 400
    n_reps = 16
    diffs_crn = [
        _diff_estimate(sim, strengths, roster_a, roster_b, 1000 + r, n_sims, crn=True)
        for r in range(n_reps)
    ]
    diffs_ind = [
        _diff_estimate(sim, strengths, roster_a, roster_b, 1000 + r, n_sims, crn=False)
        for r in range(n_reps)
    ]

    var_crn = float(np.var(diffs_crn))
    var_ind = float(np.var(diffs_ind))
    # CRN must materially reduce comparison variance (spec target >= 5x). We assert >= 5x: the shared
    # 4-team roster's large variance cancels exactly under CRN, leaving only the single swapped pick.
    assert var_crn < var_ind
    assert var_ind / max(var_crn, 1e-12) >= 5.0
