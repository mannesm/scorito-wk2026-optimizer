"""Tests for the after-extra-time knockout grid transform (to_after_extra_time)."""

from __future__ import annotations

import pytest
from scorito_contracts import ScoreGrid
from scorito_match_model import to_after_extra_time


def _grid(matrix: list[list[float]], lam_h: float | None = None, lam_a: float | None = None) -> ScoreGrid:
    return ScoreGrid(
        match_id="m",
        max_goals=len(matrix) - 1,
        matrix=tuple(tuple(r) for r in matrix),
        lambda_home=lam_h,
        lambda_away=lam_a,
    )


def test_mass_stays_normalized() -> None:
    out = to_after_extra_time(_grid([[0.2, 0.1], [0.3, 0.4]], 1.2, 1.0))
    assert out.total_mass() == pytest.approx(1.0, abs=1e-9)
    assert "after_extra_time" in out.provenance


def test_decisive_at_90_is_carried_through() -> None:
    # No draw mass on the diagonal -> extra time is never played -> decisive cells are unchanged.
    out = to_after_extra_time(_grid([[0.0, 0.6], [0.4, 0.0]], 1.0, 1.0))
    assert out.p_exact(0, 1) == pytest.approx(0.6)
    assert out.p_exact(1, 0) == pytest.approx(0.4)


def test_draw_probability_shrinks_but_stays_possible() -> None:
    # Extra time gives 30 more minutes to break a deadlock, so recorded-draw prob must DROP, yet a
    # game still level after ET goes to penalties (recorded as the draw) -> draw mass stays > 0.
    g = _grid([[0.3, 0.2], [0.2, 0.3]], 1.5, 1.5)
    draw_90 = sum(g.matrix[k][k] for k in range(len(g.matrix)))
    out = to_after_extra_time(g)
    draw_et = sum(out.matrix[k][k] for k in range(len(out.matrix)))
    assert 0.0 < draw_et < draw_90


def test_zero_et_fraction_is_identity_on_draws() -> None:
    # lam_fraction=0 -> no ET goals -> a 90' draw stays the same recorded draw.
    out = to_after_extra_time(_grid([[0.25, 0.25], [0.25, 0.25]], 1.0, 1.0), lam_fraction=0.0)
    assert out.p_exact(0, 0) == pytest.approx(0.25)
    assert out.p_exact(1, 1) == pytest.approx(0.25)


def test_empty_grid_raises() -> None:
    with pytest.raises(ValueError):
        to_after_extra_time(_grid([], 1.0, 1.0))
