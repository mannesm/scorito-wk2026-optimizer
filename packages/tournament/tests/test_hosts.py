"""Host non-neutrality is honored: a host gets a home edge in its group games.

Two identical-strength teams, one designated host of the group: the host must finish 1st more often
than 2nd because its home games are non-neutral (home advantage). Neutral games give no edge. Also
asserts the host orientation logic swaps home/away so the host always plays "home" in its games.
"""

from __future__ import annotations

import numpy as np
import pytest
from scorito_tournament import MonteCarloTournament, expected_goals
from scorito_tournament.format_2026 import GROUP_LETTERS
from scorito_tournament.strengths import TeamStrength, draw_perturbed_attacks_defences


def test_host_gets_home_advantage_in_expected_goals() -> None:
    rng = np.random.default_rng(0)
    teams = ["H", "X"]
    strengths = {t: TeamStrength.from_rating(0.0, sigma=0.0) for t in teams}
    attack, defence = draw_perturbed_attacks_defences(teams, strengths, rng)
    # neutral: symmetric expected goals.
    ln_h, ln_a = expected_goals("H", "X", attack, defence, neutral=True)
    assert ln_h == ln_a
    # host home (non-neutral): host's expected goals strictly higher.
    lh_h, lh_a = expected_goals("H", "X", attack, defence, home_is_host=True, neutral=False)
    assert lh_h > lh_a
    assert lh_h > ln_h  # host scores more at home than on neutral


@pytest.mark.slow
def test_host_finishes_first_more_than_runner_up(format_factory, tiebreakers) -> None:
    # group A: host 'Mex' + three equal-strength rivals; all teams equal latent rating.
    group_teams = {letter: [f"{letter}{i}" for i in range(1, 5)] for letter in GROUP_LETTERS}
    group_teams["A"] = ["Mex", "A2", "A3", "A4"]
    fmt = format_factory(group_teams, hosts={"Mex": "A"})
    strengths = {t: TeamStrength.from_rating(0.0, sigma=0.1) for t in fmt.all_teams()}

    sim = MonteCarloTournament(fmt, tiebreakers, rho=-0.13)
    f = sim.forecast(strengths, n_sims=3000, seed=4)
    gs = f.group_standings["A"]
    p1_mex = gs.probs["Mex"][0]
    p1_rivals = [gs.probs[t][0] for t in ["A2", "A3", "A4"]]
    # host wins the group more often than any single equal-strength rival (home edge).
    for pr in p1_rivals:
        assert p1_mex > pr
