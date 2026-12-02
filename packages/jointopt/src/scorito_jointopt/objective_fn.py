"""The swappable functional J over the CRN universe sample (ADR-0012 §4).

Three functionals of the score vector ``S_e ∈ ℝ^N`` (our total per universe) and the field score matrix
``F ∈ ℝ^{n_opp × N}`` (each opponent's total on the SAME universes — CRN-paired):

* ``ev(S_e)``      = ``mean_k S_e[k]``                                  — recovers expected points.
* ``p_win(S_e, F)``= ``mean_k 1[ S_e[k] > max_j F[j, k] ]``            — P(finish strictly above the field).
* ``e_prize(S_e, F, table)`` = ``mean_k prize(rank of S_e[k] among {S_e[k]} ∪ F[:, k])`` — expected prize.

Each returns its value PLUS its Monte-Carlo standard error (a :class:`~scorito_jointopt.types.MetricSE`),
so a leverage tilt can never pass on noise (LOCKED, R6). ``p_win`` / ``e_prize`` are DIRECTIONAL — the
field is an unmeasured proxy; never a validated win probability (the disclaimer rides on the report).

RANKING + TIES: an entry's rank in universe ``k`` is ``1 + (#field entries strictly above us)``; entries
with the IDENTICAL score share a rank block (we and any field members tied with us). ``p_win`` requires a
STRICT win over every opponent (a tie does not win). ``e_prize`` splits the tied block's payout per the
:class:`~scorito_jointopt.types.PrizeTable` tie-split rule.
"""

from __future__ import annotations

import numpy as np

from .errors import FieldRequiredError, UnknownObjectiveError
from .types import MetricSE, PrizeTable


def _require_field(field: np.ndarray | None) -> np.ndarray:
    if field is None or field.size == 0:
        raise FieldRequiredError(
            "This objective is undefined without a field of opponents. Supply a non-empty field score "
            "matrix (n_opponents x N). p_win/e_prize never silently fall back to EV (ADR-0012)."
        )
    return field


def _se_of_mean(samples: np.ndarray) -> float:
    """Standard error of the sample mean = std / sqrt(n) (population-corrected, ddof=1)."""
    n = samples.shape[0]
    if n <= 1:
        return 0.0
    return float(np.std(samples, ddof=1) / np.sqrt(n))


def j_ev(s_e: np.ndarray) -> MetricSE:
    """EV functional: the mean of ``S_e`` with the Monte-Carlo SE of the mean."""
    if s_e.size == 0:
        raise ValueError("j_ev: empty score vector.")
    return MetricSE(value=float(np.mean(s_e)), se=_se_of_mean(s_e))


def _field_max(field: np.ndarray) -> np.ndarray:
    """Per-universe best field score (max over opponents); shape (N,)."""
    return field.max(axis=0)


def j_p_win(s_e: np.ndarray, field: np.ndarray | None) -> MetricSE:
    """``p_win`` = fraction of universes where we STRICTLY beat every field entry, with binomial-ish SE.

    The per-universe indicator ``1[S_e > max_j F]`` is a Bernoulli sample; the SE of its mean is the SE of
    a proportion (``std(indicator)/sqrt(N)`` == ``sqrt(p(1-p)/N)`` up to the ddof correction).
    """
    f = _require_field(field)
    if s_e.shape[0] != f.shape[1]:
        raise ValueError(f"S_e length {s_e.shape[0]} != field universes {f.shape[1]}.")
    indicator = (s_e > _field_max(f)).astype(float)
    return MetricSE(value=float(np.mean(indicator)), se=_se_of_mean(indicator))


def _ranks(s_e: np.ndarray, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-universe (best_rank, n_tied_with_us) for OUR entry against the field.

    ``best_rank`` (1-based) = ``1 + #(field strictly above us)``. ``n_tied_with_us`` = ``1 + #(field exactly
    equal to us)`` (the size of our shared rank block). Vectorized over universes.
    """
    s = s_e[None, :]  # (1, N)
    strictly_above = (field > s).sum(axis=0)  # (N,)
    equal = (field == s).sum(axis=0)  # (N,) field members tied with us
    best_rank = 1 + strictly_above
    n_tied = 1 + equal  # include ourselves
    return best_rank, n_tied


def j_e_prize(s_e: np.ndarray, field: np.ndarray | None, table: PrizeTable) -> MetricSE:
    """``e_prize`` = mean per-universe payout under ``table`` (with its tie-split), + the SE of that mean."""
    f = _require_field(field)
    if s_e.shape[0] != f.shape[1]:
        raise ValueError(f"S_e length {s_e.shape[0]} != field universes {f.shape[1]}.")
    best_rank, n_tied = _ranks(s_e, f)
    payouts = np.array(
        [table.payout_for_block(int(best_rank[k]), int(n_tied[k])) for k in range(s_e.shape[0])],
        dtype=float,
    )
    return MetricSE(value=float(np.mean(payouts)), se=_se_of_mean(payouts))


def expected_rank(s_e: np.ndarray, field: np.ndarray | None) -> MetricSE:
    """Mean 1-based rank of our entry among the field (lower is better), + SE. Field-required."""
    f = _require_field(field)
    best_rank, _ = _ranks(s_e, f)
    return MetricSE(value=float(np.mean(best_rank)), se=_se_of_mean(best_rank.astype(float)))


def evaluate_objective(
    name: str,
    s_e: np.ndarray,
    field: np.ndarray | None = None,
    *,
    prize_table: PrizeTable | None = None,
) -> MetricSE:
    """Dispatch the named functional. ``ev`` ignores the field; ``p_win``/``e_prize`` require it.

    Raises :class:`FieldRequiredError` for a win objective with no field, and :class:`UnknownObjectiveError`
    for an unknown name (no silent fallback).
    """
    if name == "ev":
        return j_ev(s_e)
    if name == "p_win":
        return j_p_win(s_e, field)
    if name == "e_prize":
        if prize_table is None:
            raise ValueError("e_prize requires a PrizeTable.")
        return j_e_prize(s_e, field, prize_table)
    raise UnknownObjectiveError(
        f"Unknown objective {name!r}. Known: ('ev', 'p_win', 'e_prize')."
    )
