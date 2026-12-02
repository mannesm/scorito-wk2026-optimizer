"""Invert de-vigged market probabilities → Dixon-Coles goal model (single globally-fixed ρ).

The market gives us **3 constraints** (1X2 sums to 1 → 2 free + P(over 2.5) → 1) which identifies
(λ_home, λ_away) **only if ρ is fixed** (R7/ADR-0008). We reparametrize as
``supremacy = λ_home - λ_away`` and ``total = λ_home + λ_away`` for a well-behaved 2-D solve, and use
``scipy.optimize.least_squares`` to match [p_home, p_draw, p_away, p_over_2_5] (4 residuals, 2
unknowns — over-determined but consistent, which makes the solve robust).

The grid is a Dixon-Coles low-score-corrected matrix: independent Poisson(λ)×Poisson(μ) reweighted by
τ(ρ) on {0-0, 0-1, 1-0, 1-1}. The same τ(ρ) is used in the solve and the emitted grid so the grid's
1X2 marginals are internally consistent with the ρ used.
"""

from __future__ import annotations

import math

import numpy as np
import structlog
from scipy.optimize import least_squares
from scipy.stats import poisson
from scorito_contracts import DevigResult, GridSource, ScoreGrid

from .config import MatchModelSettings, get_match_model_settings
from .errors import GridNormalizationError, InversionError, ReproductionError

log = structlog.get_logger(__name__)

_TOTALS_LINE = 2.5


def _tau(h: int, a: int, lam: float, mu: float, rho: float) -> float:
    """Dixon-Coles (1997) low-score correction factor τ for cell (h, a)."""
    if h == 0 and a == 0:
        return 1.0 - lam * mu * rho
    if h == 0 and a == 1:
        return 1.0 + lam * rho
    if h == 1 and a == 0:
        return 1.0 + mu * rho
    if h == 1 and a == 1:
        return 1.0 - rho
    return 1.0


def dixon_coles_matrix(lam: float, mu: float, rho: float, max_goals: int) -> np.ndarray:
    """(max_goals+1)x(max_goals+1) Dixon-Coles probability matrix, normalized to sum 1.

    matrix[h][a] = P(home=h, away=a). Raises InversionError on non-finite / non-positive mass.
    """
    if not (lam > 0 and mu > 0):
        raise InversionError(f"Non-positive goal expectations (lambda={lam}, mu={mu}).")
    n = max_goals + 1
    home_pmf = poisson.pmf(np.arange(n), lam)
    away_pmf = poisson.pmf(np.arange(n), mu)
    mat = np.outer(home_pmf, away_pmf)
    # apply tau only on the 4 low-score cells
    for h, a in ((0, 0), (0, 1), (1, 0), (1, 1)):
        mat[h, a] *= _tau(h, a, lam, mu, rho)
    total = mat.sum()
    if not np.isfinite(total) or total <= 0:
        raise InversionError(f"Degenerate Dixon-Coles matrix (mass={total}).")
    return mat / total


def _marginals(mat: np.ndarray, line: float = _TOTALS_LINE) -> tuple[float, float, float, float]:
    """(p_home, p_draw, p_away, p_over) from a probability matrix at the given O/U `line`."""
    n = mat.shape[0]
    idx_h = np.arange(n)[:, None]
    idx_a = np.arange(n)[None, :]
    p_home = float(mat[idx_h > idx_a].sum())
    p_draw = float(np.trace(mat))
    p_away = float(mat[idx_h < idx_a].sum())
    over_mask = (idx_h + idx_a) > line
    p_over = float(mat[over_mask].sum())
    return p_home, p_draw, p_away, p_over


def _sup_tot_to_lam_mu(sup: float, tot: float) -> tuple[float, float]:
    lam = (tot + sup) / 2.0
    mu = (tot - sup) / 2.0
    return lam, mu


def invert_to_lambdas(
    dv: DevigResult,
    rho: float,
    max_goals: int = 10,
    tol: float = 1e-9,
) -> tuple[float, float]:
    """Solve for (lambda_home, lambda_away) reproducing the de-vigged targets at fixed ρ.

    Reparametrized on (supremacy, total). Raises InversionError if the solve fails to converge or
    produces non-positive goal expectations.
    """
    targets = np.array([dv.p_home, dv.p_draw, dv.p_away, dv.p_over_2_5], dtype=float)
    line = dv.total_line
    # EQUAL weighting of the 4 targets. At fixed rho the grid has 2 DoF (lambda, mu) vs 3 DoF of market
    # info (1X2 split = 2 + P(over) = 1), so it is over-determined by 1 and cannot satisfy all exactly.
    # Empirically (verified across even/fav/away/high-total/live fixtures) equal weights keep BOTH the
    # 1X2 split (toto-critical) AND the total (scoreline-shape-critical for the 45-pt exact) small; the
    # only material residual is the draw of a strong favorite in a low-scoring game (~0.03), an
    # irreducible fixed-rho Dixon-Coles limitation (we do NOT free rho per match — ADR-0008). The line
    # used for P(over) is dv.total_line (markets serve 2.25/2.5/2.75), not an assumed 2.5.
    weights = np.array([1.0, 1.0, 1.0, 1.0], dtype=float)

    def residuals(x: np.ndarray) -> np.ndarray:
        sup, tot = float(x[0]), float(x[1])
        lam, mu = _sup_tot_to_lam_mu(sup, tot)
        if not (lam > 1e-6 and mu > 1e-6):
            # steer the solver back into the feasible region with a large penalty
            return np.full(4, 10.0)
        mat = dixon_coles_matrix(lam, mu, rho, max_goals)
        return (np.array(_marginals(mat, line)) - targets) * weights

    # Initial guess: supremacy from the home/away balance, total from an over-rate heuristic.
    # A higher p_over_2_5 implies a higher total; map [0,1] -> ~[1.4, 4.5] as a sane start.
    sup0 = float(np.clip(dv.p_home - dv.p_away, -3.0, 3.0))
    tot0 = float(np.clip(1.6 + 3.0 * dv.p_over_2_5, 0.5, 6.0))

    result = least_squares(
        residuals,
        x0=np.array([sup0, tot0]),
        method="lm",
        ftol=tol,
        xtol=tol,
        gtol=tol,
        max_nfev=2000,
    )
    if not result.success and result.status <= 0:
        raise InversionError(
            f"least_squares failed to converge (status={result.status}, msg={result.message!r})."
        )
    sup, tot = float(result.x[0]), float(result.x[1])
    lam, mu = _sup_tot_to_lam_mu(sup, tot)
    if not (lam > 0 and mu > 0):
        raise InversionError(
            f"Solve produced non-positive goal expectations (lambda={lam}, mu={mu})."
        )
    if not all(math.isfinite(v) for v in (lam, mu)):
        raise InversionError(f"Solve produced non-finite goal expectations (lambda={lam}, mu={mu}).")
    return lam, mu


def build_market_grid(
    match_id: str,
    lambda_home: float,
    lambda_away: float,
    rho: float,
    max_goals: int = 10,
    *,
    provenance: tuple[str, ...] = (),
    settings: MatchModelSettings | None = None,
) -> ScoreGrid:
    """Build a normalized Dixon-Coles ScoreGrid (source=MARKET) from (λ, μ, ρ).

    Raises GridNormalizationError if the matrix does not sum to 1 within grid_sum_tol.
    """
    settings = settings or get_match_model_settings()
    mat = dixon_coles_matrix(lambda_home, lambda_away, rho, max_goals)
    total = float(mat.sum())
    if abs(total - 1.0) > settings.grid_sum_tol:
        raise GridNormalizationError(
            f"Grid for {match_id} sums to {total} (tol={settings.grid_sum_tol})."
        )
    matrix = tuple(tuple(float(p) for p in row) for row in mat)
    return ScoreGrid(
        match_id=match_id,
        max_goals=max_goals,
        matrix=matrix,
        lambda_home=float(lambda_home),
        lambda_away=float(lambda_away),
        rho=float(rho),
        source=GridSource.MARKET,
        provenance=provenance,
    )


def grid_from_devig(
    match_id: str,
    dv: DevigResult,
    *,
    settings: MatchModelSettings | None = None,
    provenance: tuple[str, ...] = (),
) -> ScoreGrid:
    """Full pipeline: de-vigged probs -> solve (fixed ρ) -> build grid -> verify reproduction.

    Raises ReproductionError if the grid does not reproduce the input 1X2 + P(over 2.5) within
    reproduce_tol (the closed-loop correctness check).
    """
    settings = settings or get_match_model_settings()
    rho = settings.fixed_rho
    lam, mu = invert_to_lambdas(dv, rho, settings.max_goals, tol=settings.solve_tol)
    grid = build_market_grid(
        match_id, lam, mu, rho, settings.max_goals, provenance=provenance, settings=settings
    )
    # closed-loop reproduction check: 1X2 split (primary) within reproduce_tol; P(over) (secondary)
    # within the looser reproduce_tol_totals.
    p_home, p_draw, p_away = grid.home_draw_away()
    p_over = grid.p_over(dv.total_line)
    res_1x2 = max(
        abs(p_home - dv.p_home),
        abs(p_draw - dv.p_draw),
        abs(p_away - dv.p_away),
    )
    res_over = abs(p_over - dv.p_over_2_5)
    if res_1x2 > settings.reproduce_tol or res_over > settings.reproduce_tol_totals:
        raise ReproductionError(
            f"Market grid for {match_id} does not reproduce inputs "
            f"(1X2 residual={res_1x2:.5f} tol={settings.reproduce_tol}; "
            f"P(over) residual={res_over:.5f} tol={settings.reproduce_tol_totals}; "
            f"got 1X2=({p_home:.4f},{p_draw:.4f},{p_away:.4f}) p_over={p_over:.4f})."
        )
    residual = max(res_1x2, res_over)
    log.info(
        "market_grid",
        match_id=match_id,
        lambda_home=lam,
        lambda_away=mu,
        rho=rho,
        reproduction_residual=residual,
        source="market",
    )
    return grid
