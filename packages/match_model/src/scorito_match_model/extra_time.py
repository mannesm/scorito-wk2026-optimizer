"""After-extra-time recorded-score grid transform for knockout rounds.

Scorito scores knockout scorelines AFTER EXTRA TIME (``operational.ko_score_basis = after_extra_time``;
the penalty shootout is excluded). So a 90-minute MARKET grid (built from regulation 1X2 + O/U) is the
wrong basis for a knockout pick — it must be extended to the 120-minute RECORDED score:

  * a result that is DECISIVE at 90' is recorded as-is (no extra time is played);
  * a 90' DRAW plays +30' of extra time — modelled as independent Poisson goals per side at a fraction
    of the 90' scoring rate — so part of the draw mass converts to a decisive higher score;
  * a tie still level after extra time goes to PENALTIES and is recorded as the post-ET DRAW (shootout
    goals are excluded), so recorded draws remain possible (just rarer than at 90').

The extra-time parameters are MODELLING assumptions, not verified scoring rules, so they live here as
documented, overridable defaults (not in ``config/scoring_rules.yaml``).
"""

from __future__ import annotations

import math

from scorito_contracts import ScoreGrid

# 30 extra-time minutes / 90 regulation minutes: the fraction of the 90' lambda played in ET.
DEFAULT_ET_LAMBDA_FRACTION = 1.0 / 3.0
# ET scoring intensity relative to a pure pro-rata extrapolation (1.0 = pro-rata; <1 = cagier ET).
DEFAULT_ET_INTENSITY = 1.0
# Max extra goals per side modelled in ET; the Poisson tail beyond this is negligible.
DEFAULT_ET_EXTRA_GOALS = 4


def _poisson_pmf(lam: float, k: int) -> float:
    return math.exp(-lam) * lam**k / math.factorial(k)


def _side_lambda(grid: ScoreGrid, *, home: bool) -> float:
    """A side's 90' expected goals: the stored grid lambda, else the matrix mean."""
    lam = grid.lambda_home if home else grid.lambda_away
    if lam is not None:
        return float(lam)
    return sum(
        p * (i if home else j)
        for i, row in enumerate(grid.matrix)
        for j, p in enumerate(row)
    )


def to_after_extra_time(
    grid: ScoreGrid,
    *,
    lam_fraction: float = DEFAULT_ET_LAMBDA_FRACTION,
    intensity: float = DEFAULT_ET_INTENSITY,
    extra: int = DEFAULT_ET_EXTRA_GOALS,
) -> ScoreGrid:
    """Convert a 90-minute :class:`ScoreGrid` to the 120-minute RECORDED-score grid.

    Decisive-at-90 cells are carried through unchanged; each 90' draw cell ``(d, d)`` is spread over
    extra-time outcomes ``(d + eh, d + ea)`` with independent Poisson ET goals per side (rate =
    90' lambda x ``lam_fraction`` x ``intensity``). A still-level ET (``eh == ea``) stays a recorded
    draw (penalty shootout excluded). The result is renormalised to sum to 1.

    Pure + deterministic. Raises ``ValueError`` on a non-probability grid (defence-in-depth).
    """
    if lam_fraction < 0 or intensity < 0 or extra < 0:
        raise ValueError("lam_fraction, intensity and extra must be non-negative.")
    n = len(grid.matrix)
    if n == 0:
        raise ValueError("Cannot extend an empty grid to extra time.")

    lam_h = _side_lambda(grid, home=True) * lam_fraction * intensity
    lam_a = _side_lambda(grid, home=False) * lam_fraction * intensity
    et_h = [_poisson_pmf(lam_h, k) for k in range(extra + 1)]
    et_a = [_poisson_pmf(lam_a, k) for k in range(extra + 1)]

    m = n + extra
    out = [[0.0] * m for _ in range(m)]
    for i in range(n):
        row = grid.matrix[i]
        for j in range(len(row)):
            p = row[j]
            if p == 0.0:
                continue
            if i != j:  # decisive at 90' -> recorded as-is
                out[i][j] += p
            else:  # 90' draw d-d -> play extra time
                for eh in range(extra + 1):
                    for ea in range(extra + 1):
                        out[i + eh][j + ea] += p * et_h[eh] * et_a[ea]

    total = sum(v for r in out for v in r)
    if total <= 0.0:
        raise ValueError("After-extra-time grid has non-positive mass.")
    matrix = tuple(tuple(v / total for v in r) for r in out)
    return ScoreGrid(
        match_id=grid.match_id,
        max_goals=m - 1,
        matrix=matrix,
        lambda_home=grid.lambda_home,
        lambda_away=grid.lambda_away,
        rho=grid.rho,
        source=grid.source,
        provenance=(*grid.provenance, "after_extra_time"),
    )
