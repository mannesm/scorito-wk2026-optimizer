"""Monte-Carlo statistical + determinism tests on synthetic strengths."""

from __future__ import annotations

import pytest
from scorito_contracts import Phase
from scorito_tournament import (
    KO_PHASES,
    MonteCarloTournament,
    TeamStrength,
    TournamentFormat,
)

N_SIMS = 4000
SEED = 2026


def _sim(fmt: TournamentFormat, tiebreakers: tuple[str, ...]) -> MonteCarloTournament:
    return MonteCarloTournament(fmt, tiebreakers, rho=-0.13)


@pytest.mark.slow
def test_dominant_team_has_highest_p_champion(
    synthetic_format: TournamentFormat,
    graded_strengths: dict[str, TeamStrength],
    tiebreakers: tuple[str, ...],
) -> None:
    sim = _sim(synthetic_format, tiebreakers)
    f = sim.forecast(graded_strengths, n_sims=N_SIMS, seed=SEED)
    top, band = f.champion()
    assert top == "A1"
    # the dominant team must clearly lead the field.
    second = sorted(f.p_champion.values(), key=lambda b: b.p, reverse=True)[1]
    assert band.p > second.p
    assert band.p > 0.10  # rating 2.5 dominant team wins a large share


@pytest.mark.slow
def test_p_reach_monotone_decreasing_by_round(
    synthetic_format: TournamentFormat,
    graded_strengths: dict[str, TeamStrength],
    tiebreakers: tuple[str, ...],
) -> None:
    sim = _sim(synthetic_format, tiebreakers)
    f = sim.forecast(graded_strengths, n_sims=N_SIMS, seed=SEED)
    team = "A1"
    # p_reach[FINAL] already == P(played the final); p_champion is the strictly-deeper "won it".
    seq = [f.p_reach[ph][team].p for ph in KO_PHASES] + [f.p_champion[team].p]
    for earlier, later in zip(seq[:-1], seq[1:], strict=True):
        assert later <= earlier + 1e-12  # non-increasing across rounds


@pytest.mark.slow
def test_probabilities_well_formed(
    synthetic_format: TournamentFormat,
    graded_strengths: dict[str, TeamStrength],
    tiebreakers: tuple[str, ...],
) -> None:
    sim = _sim(synthetic_format, tiebreakers)
    f = sim.forecast(graded_strengths, n_sims=N_SIMS, seed=SEED)
    teams = list(synthetic_format.all_teams())

    # all P in [0,1]
    for band in f.p_champion.values():
        assert 0.0 <= band.p <= 1.0
    for ph in KO_PHASES:
        for band in f.p_reach[ph].values():
            assert 0.0 <= band.p <= 1.0

    # sum of P(champion) over teams ~ 1.
    assert abs(sum(b.p for b in f.p_champion.values()) - 1.0) < 1e-9

    # sum of P(reach phase) == expected count for each KO phase.
    expected_counts = {Phase.R32: 32, Phase.R16: 16, Phase.QF: 8, Phase.SF: 4, Phase.FINAL: 2}
    for ph, exp in expected_counts.items():
        total = sum(f.p_reach[ph][t].p for t in teams)
        assert abs(total - exp) < 1e-6


@pytest.mark.slow
def test_group_standings_rows_and_columns_sum_to_one(
    synthetic_format: TournamentFormat,
    graded_strengths: dict[str, TeamStrength],
    tiebreakers: tuple[str, ...],
) -> None:
    sim = _sim(synthetic_format, tiebreakers)
    f = sim.forecast(graded_strengths, n_sims=N_SIMS, seed=SEED)
    for letter, gs in f.group_standings.items():
        teams = list(gs.probs)
        # each team's row (P1..P4) sums to 1.
        for t in teams:
            assert abs(sum(gs.probs[t]) - 1.0) < 1e-9, (letter, t)
        # each position column sums to 1 across the 4 teams.
        for col in range(4):
            colsum = sum(gs.probs[t][col] for t in teams)
            assert abs(colsum - 1.0) < 1e-9, (letter, col)


@pytest.mark.slow
def test_crn_reproducibility_same_seed_identical(
    synthetic_format: TournamentFormat,
    graded_strengths: dict[str, TeamStrength],
    tiebreakers: tuple[str, ...],
) -> None:
    sim = _sim(synthetic_format, tiebreakers)
    f1 = sim.forecast(graded_strengths, n_sims=1500, seed=99, crn=True)
    f2 = sim.forecast(graded_strengths, n_sims=1500, seed=99, crn=True)
    # byte-identical champion probabilities (and bands).
    for t in f1.p_champion:
        assert f1.p_champion[t].p == f2.p_champion[t].p
        assert f1.p_champion[t].se == f2.p_champion[t].se
    # universe #k reproducible.
    u_a = sim.universe(graded_strengths, sim_index=7, seed=99)
    u_b = sim.universe(graded_strengths, sim_index=7, seed=99)
    assert u_a.champion == u_b.champion
    assert u_a.reached == u_b.reached


@pytest.mark.slow
def test_different_seed_varies_within_standard_error(
    synthetic_format: TournamentFormat,
    graded_strengths: dict[str, TeamStrength],
    tiebreakers: tuple[str, ...],
) -> None:
    sim = _sim(synthetic_format, tiebreakers)
    f1 = sim.forecast(graded_strengths, n_sims=N_SIMS, seed=1, crn=True)
    f2 = sim.forecast(graded_strengths, n_sims=N_SIMS, seed=2, crn=True)
    p1 = f1.p_champion["A1"].p
    p2 = f2.p_champion["A1"].p
    # different seeds -> some variation, but small (within a few SE for a stable estimate).
    se = f1.p_champion["A1"].se
    assert p1 != p2
    assert abs(p1 - p2) < 6.0 * se


def test_missing_strength_raises(
    synthetic_format: TournamentFormat, tiebreakers: tuple[str, ...]
) -> None:
    from scorito_tournament import StrengthError

    sim = _sim(synthetic_format, tiebreakers)
    incomplete = {t: TeamStrength() for t in list(synthetic_format.all_teams())[:-1]}
    with pytest.raises(StrengthError):
        sim.forecast(incomplete, n_sims=10, seed=0)


def test_empty_tiebreakers_raises(synthetic_format: TournamentFormat) -> None:
    from scorito_tournament import SimulationError

    with pytest.raises(SimulationError):
        MonteCarloTournament(synthetic_format, ())
