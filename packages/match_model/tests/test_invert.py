"""Inversion: round-trip reproduction, grid normalization, fixed-rho invariant, sane lambda split."""

from __future__ import annotations

import pytest
from scorito_contracts import DevigResult, GridSource
from scorito_match_model import (
    RHO,
    build_market_grid,
    devig,
    dixon_coles_matrix,
    get_match_model_settings,
    grid_from_devig,
    invert_to_lambdas,
)
from scorito_match_model.config import MatchModelSettings
from scorito_match_model.errors import GridNormalizationError, InversionError, ReproductionError

REPRO_TOL = 2e-2  # spec: reproduce de-vigged 1X2 + P(over) within ~0.02


@pytest.fixture
def settings() -> MatchModelSettings:
    return get_match_model_settings()


def _devig_targets():
    return [
        DevigResult(p_home=0.50, p_draw=0.27, p_away=0.23, p_over_2_5=0.52),  # slight fav, even total
        DevigResult(p_home=0.72, p_draw=0.18, p_away=0.10, p_over_2_5=0.45),  # strong fav, low total
        DevigResult(p_home=0.33, p_draw=0.30, p_away=0.37, p_over_2_5=0.40),  # away edge, low total
        DevigResult(p_home=0.45, p_draw=0.24, p_away=0.31, p_over_2_5=0.66),  # high total
    ]


@pytest.mark.parametrize("dv", _devig_targets())
def test_grid_sums_to_one(dv, settings) -> None:
    grid = grid_from_devig("M", dv, settings=settings)
    assert grid.total_mass() == pytest.approx(1.0, abs=settings.grid_sum_tol * 10)


@pytest.mark.parametrize("dv", _devig_targets())
def test_round_trip_reproduces_inputs(dv, settings) -> None:
    # 1X2 (primary) within reproduce_tol; P(over) (secondary) within the looser totals tol.
    grid = grid_from_devig("M", dv, settings=settings)
    p_home, p_draw, p_away = grid.home_draw_away()
    p_over = grid.p_over(2.5)
    assert p_home == pytest.approx(dv.p_home, abs=settings.reproduce_tol)
    assert p_draw == pytest.approx(dv.p_draw, abs=settings.reproduce_tol)
    assert p_away == pytest.approx(dv.p_away, abs=settings.reproduce_tol)
    assert p_over == pytest.approx(dv.p_over_2_5, abs=settings.reproduce_tol_totals)


def test_strong_favorite_high_p_home_and_lambda_split() -> None:
    dv = DevigResult(p_home=0.72, p_draw=0.18, p_away=0.10, p_over_2_5=0.50)
    rho = get_match_model_settings().fixed_rho
    lam, mu = invert_to_lambdas(dv, rho)
    assert lam > mu  # home expected to score more
    assert lam > 0 and mu > 0
    grid = build_market_grid("M", lam, mu, rho)
    assert grid.home_draw_away()[0] > 0.6


def test_fixed_rho_used_across_distinct_matches(settings) -> None:
    grids = [grid_from_devig(f"M{i}", dv, settings=settings) for i, dv in enumerate(_devig_targets())]
    rhos = {g.rho for g in grids}
    assert rhos == {settings.fixed_rho}
    assert settings.fixed_rho == RHO  # default -0.13


def test_market_grid_source_and_provenance() -> None:
    dv = DevigResult(p_home=0.5, p_draw=0.27, p_away=0.23, p_over_2_5=0.52)
    grid = grid_from_devig("M", dv, provenance=("region:eu", "h2h_3_way:pinnacle"))
    assert grid.source == GridSource.MARKET
    assert grid.lambda_home is not None and grid.lambda_away is not None
    assert "h2h_3_way:pinnacle" in grid.provenance


def test_full_pipeline_from_odds(favorite_odds) -> None:
    dv = devig(favorite_odds)
    grid = grid_from_devig(favorite_odds.match_id, dv)
    p_home, _, _ = grid.home_draw_away()
    assert p_home == pytest.approx(dv.p_home, abs=REPRO_TOL)


def test_dixon_coles_matrix_normalized() -> None:
    mat = dixon_coles_matrix(1.5, 1.1, RHO, 10)
    assert mat.sum() == pytest.approx(1.0, abs=1e-12)
    assert (mat >= 0).all()


def test_negative_lambda_grid_raises() -> None:
    with pytest.raises(InversionError):
        dixon_coles_matrix(-0.5, 1.0, RHO, 10)


def test_grid_normalizes_within_default_tol() -> None:
    # the built grid is normalized; even a very tight (1e-12) tol passes (post-norm residual ~eps).
    s = MatchModelSettings(grid_sum_tol=1e-12)
    grid = build_market_grid("M", 1.2, 1.0, RHO, 10, settings=s)
    assert grid.total_mass() == pytest.approx(1.0, abs=1e-9)


def test_grid_normalization_error_raised_when_tol_unsatisfiable() -> None:
    # a negative tol can never be satisfied -> the guard must raise (proves it is not a no-op).
    s = MatchModelSettings(grid_sum_tol=-1.0)
    with pytest.raises(GridNormalizationError):
        build_market_grid("M", 1.2, 1.0, RHO, 10, settings=s)


def test_reproduction_error_raised_on_unreachable_target() -> None:
    # A pathological target where p_draw is implausibly high cannot be reproduced by any DC grid.
    dv = DevigResult(p_home=0.05, p_draw=0.90, p_away=0.05, p_over_2_5=0.99)
    s = MatchModelSettings(reproduce_tol=1e-4)
    with pytest.raises(ReproductionError):
        grid_from_devig("M", dv, settings=s)
