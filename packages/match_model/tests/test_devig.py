"""De-vig: multiplicative, sums to 1, separate books, degenerate-book error paths."""

from __future__ import annotations

import pytest
from scorito_match_model import devig, devig_outrights
from scorito_match_model.errors import DevigError

from .conftest import odds_snapshot


def test_multiplicative_1x2_sums_to_one(even_odds) -> None:
    dv = devig(even_odds)
    assert dv.method == "multiplicative"
    assert abs(dv.p_home + dv.p_draw + dv.p_away - 1.0) < 1e-12


def test_devig_matches_hand_computed_multiplicative() -> None:
    # multiplicative de-vig == (1/odds) normalized to sum 1, per book.
    snap = odds_snapshot("HAND", 2.0, 3.5, 4.0, 1.9, 2.0)
    dv = devig(snap)
    inv = [1 / 2.0, 1 / 3.5, 1 / 4.0]
    s = sum(inv)
    assert dv.p_home == pytest.approx(inv[0] / s, abs=1e-9)
    assert dv.p_draw == pytest.approx(inv[1] / s, abs=1e-9)
    assert dv.p_away == pytest.approx(inv[2] / s, abs=1e-9)
    # over/under de-vigged independently
    over_inv = [1 / 1.9, 1 / 2.0]
    assert dv.p_over_2_5 == pytest.approx(over_inv[0] / sum(over_inv), abs=1e-9)


def test_over_under_is_separate_book(favorite_odds) -> None:
    dv = devig(favorite_odds)
    # p_over is from the totals book only, independent of 1X2
    assert 0.0 < dv.p_over_2_5 < 1.0


def test_favorite_has_high_p_home(favorite_odds) -> None:
    dv = devig(favorite_odds)
    assert dv.p_home > 0.6
    assert dv.p_home > dv.p_away


def test_devig_resolves_team_name_labels(nld, usa) -> None:
    # The Odds API labels h2h outcomes with team display names
    snap = odds_snapshot(
        "NAMES",
        2.6,
        3.2,
        2.9,
        1.95,
        1.95,
        home_label="Netherlands",
        away_label="United States",
    )
    from scorito_match_model import devig as _devig

    dv = _devig(snap, home_team="Netherlands", away_team="United States")
    assert abs(dv.p_home + dv.p_draw + dv.p_away - 1.0) < 1e-12


def test_missing_totals_raises(nld, usa) -> None:
    snap = odds_snapshot("NOTOTAL", 2.6, 3.2, 2.9, 0, 0, include_totals=False)
    with pytest.raises(DevigError, match="TOTALS"):
        devig(snap)


def test_two_way_h2h_routes_to_history_via_error() -> None:
    snap = odds_snapshot("TWOWAY", 1.8, 0, 2.1, 1.95, 1.95, three_way=False)
    with pytest.raises(DevigError, match="2-way"):
        devig(snap)


def test_non_multiplicative_method_rejected(even_odds) -> None:
    with pytest.raises(DevigError, match="multiplicative"):
        devig(even_odds, method="power")


# ------------------------------------------------------------------ N-way outrights de-vig


def test_devig_outrights_sums_to_one() -> None:
    probs = devig_outrights({"A": 2.0, "B": 4.0, "C": 5.0, "D": 10.0})
    assert abs(sum(probs.values()) - 1.0) < 1e-12
    # ordering preserved: shortest odds => highest P(champion)
    assert probs["A"] > probs["B"] > probs["C"] > probs["D"]


def test_devig_outrights_known_overround() -> None:
    # Two-team book at 1.5 / 2.5: raw 1/odds = 0.6667 + 0.4 = 1.0667 (6.67% overround).
    # Multiplicative de-vig normalizes: p_A = 0.6667/1.0667, p_B = 0.4/1.0667.
    odds = {"A": 1.5, "B": 2.5}
    probs = devig_outrights(odds)
    inv = {k: 1.0 / v for k, v in odds.items()}
    s = sum(inv.values())
    assert probs["A"] == pytest.approx(inv["A"] / s, abs=1e-9)
    assert probs["B"] == pytest.approx(inv["B"] / s, abs=1e-9)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-12)


def test_devig_outrights_single_team() -> None:
    assert devig_outrights({"Solo": 3.0}) == {"Solo": pytest.approx(1.0)}


def test_devig_outrights_rejects_empty() -> None:
    with pytest.raises(DevigError, match="empty"):
        devig_outrights({})


def test_devig_outrights_rejects_bad_odds() -> None:
    with pytest.raises(DevigError, match="> 1"):
        devig_outrights({"A": 2.0, "B": 1.0})  # 1.0 is not a valid decimal odd (> 1)
    with pytest.raises(DevigError, match="> 1"):
        devig_outrights({"A": 2.0, "B": 0.5})
