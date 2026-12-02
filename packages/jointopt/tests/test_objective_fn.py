"""The swappable functional J: ev / p_win / e_prize, their SE bands, and field-required refusal."""

from __future__ import annotations

import numpy as np
import pytest
from scorito_jointopt import evaluate_objective, j_e_prize, j_ev, j_p_win
from scorito_jointopt.errors import FieldRequiredError, UnknownObjectiveError
from scorito_jointopt.objective_fn import expected_rank
from scorito_jointopt.types import PrizeTable


def test_j_ev_is_mean_with_se() -> None:
    s = np.array([10.0, 20.0, 30.0, 40.0])
    m = j_ev(s)
    assert m.value == pytest.approx(25.0)
    assert m.se == pytest.approx(float(np.std(s, ddof=1) / np.sqrt(4)))
    assert np.isfinite(m.se)


def test_j_p_win_matches_bruteforce() -> None:
    """p_win == mean of the strict-win indicator vs the per-universe field max."""
    s = np.array([10.0, 5.0, 8.0, 20.0])
    field = np.array(
        [
            [9.0, 6.0, 8.0, 19.0],  # opp A
            [7.0, 4.0, 7.0, 21.0],  # opp B
        ]
    )
    # universe 0: s=10 > max(9,7) -> win; 1: 5 < 6 -> no; 2: 8 == 8 -> NOT strict -> no; 3: 20 < 21 -> no.
    expected = 1.0 / 4.0
    m = j_p_win(s, field)
    assert m.value == pytest.approx(expected)
    assert 0.0 <= m.value <= 1.0
    assert np.isfinite(m.se)


def test_p_win_in_range_and_se_finite() -> None:
    rng = np.random.default_rng(0)
    s = rng.normal(1500, 50, size=300)
    field = rng.normal(1490, 50, size=(40, 300))
    m = j_p_win(s, field)
    assert 0.0 <= m.value <= 1.0
    assert m.se >= 0.0 and np.isfinite(m.se)


def test_field_required_raises() -> None:
    s = np.array([1.0, 2.0, 3.0])
    with pytest.raises(FieldRequiredError):
        j_p_win(s, None)
    with pytest.raises(FieldRequiredError):
        j_p_win(s, np.empty((0, 3)))
    with pytest.raises(FieldRequiredError):
        j_e_prize(s, None, PrizeTable(tiers=((1, 100.0),)))
    with pytest.raises(FieldRequiredError):
        expected_rank(s, None)


def test_e_prize_handcomputed() -> None:
    """e_prize against a hand-computed tiered table."""
    s = np.array([100.0, 50.0])
    field = np.array(
        [
            [90.0, 60.0],  # opp A
            [80.0, 55.0],  # opp B
        ]
    )
    # universe 0: s=100 is best -> rank 1; universe 1: s=50 below 60,55 -> rank 3.
    table = PrizeTable(tiers=((1, 1000.0), (3, 100.0)), payout_outside=0.0)
    m = j_e_prize(s, field, table)
    # payout: rank1 -> 1000, rank3 -> 100 ; mean = 550
    assert m.value == pytest.approx(550.0)


def test_e_prize_tie_split() -> None:
    """Two-way tie for rank 1 splits the sum of ranks 1 and 2's payouts (the standard pool tie-split)."""
    s = np.array([100.0])
    field = np.array([[100.0], [50.0]])  # opp A ties us at 100, opp B below
    table = PrizeTable(tiers=((1, 1000.0), (2, 200.0)), payout_outside=0.0, tie_split="split")
    m = j_e_prize(s, field, table)
    # we + opp A share ranks 1,2 -> (1000 + 200) / 2 = 600 each.
    assert m.value == pytest.approx(600.0)

    table_first = table.model_copy(update={"tie_split": "first"})
    m2 = j_e_prize(s, field, table_first)
    assert m2.value == pytest.approx(1000.0)  # optimistic: best rank's payout


def test_expected_rank_lower_is_better() -> None:
    s = np.array([100.0, 100.0])
    strong_field = np.array([[200.0, 200.0], [150.0, 150.0]])  # we are always 3rd
    weak_field = np.array([[10.0, 10.0], [20.0, 20.0]])  # we are always 1st
    assert expected_rank(s, strong_field).value == pytest.approx(3.0)
    assert expected_rank(s, weak_field).value == pytest.approx(1.0)


def test_evaluate_objective_dispatch() -> None:
    s = np.array([10.0, 20.0])
    field = np.array([[5.0, 25.0]])
    assert evaluate_objective("ev", s).value == pytest.approx(15.0)
    assert 0.0 <= evaluate_objective("p_win", s, field).value <= 1.0
    assert evaluate_objective("e_prize", s, field, prize_table=PrizeTable(tiers=((1, 1.0),))).value >= 0.0
    with pytest.raises(UnknownObjectiveError):
        evaluate_objective("nonsense", s)
    with pytest.raises(ValueError):
        evaluate_objective("e_prize", s, field)  # missing PrizeTable
