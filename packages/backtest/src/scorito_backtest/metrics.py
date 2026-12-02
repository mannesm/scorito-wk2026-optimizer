"""Probabilistic-forecast metrics for the 1X2 (Home/Draw/Away) backtest.

RPS is the HEADLINE metric (ordinal — Constantinou & Fenton 2012), not accuracy (WP7 §3, LOCKED).
Brier and log-loss are secondary. A reliability/calibration binning (predicted vs observed frequency,
n per bin) and its summary ECE feed the required reliability diagram.

We implement RPS directly here (closed form, vectorised, deterministic) so the gate runs with NO
penaltyblog dependency — the offline overnight gate must not need a Cython wheel. The implementation
is pinned to ``pb.metrics.rps_array`` by a unit test (``test_rps_matches_pb``) and to a hand-computed
value, so the two never silently diverge (WP7 §6 ``test_rps_matches_pb``).

Outcome encoding (ordinal): 0 = Home, 1 = Draw, 2 = Away. This matches both the ``ScoreGrid``
``home_draw_away()`` ordering and ``pb.metrics`` (P[Home], P[Draw], P[Away]; y_true 0/1/2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .errors import MetricError

# Public outcome encoding.
HOME, DRAW, AWAY = 0, 1, 2
_N_OUTCOMES = 3


def outcome_index(home_score: int, away_score: int) -> int:
    """Ordinal 1X2 index for a realized scoreline (0=home win, 1=draw, 2=away win)."""
    if home_score > away_score:
        return HOME
    if home_score == away_score:
        return DRAW
    return AWAY


def _as_prob_matrix(
    probs: Sequence[Sequence[float]] | np.ndarray, *, n_outcomes: int = _N_OUTCOMES
) -> np.ndarray:
    """Coerce to a writable float64 (n, k) array; validate shape, finiteness, non-negativity, sum≈1.

    Writable copy guards the penaltyblog scipy>=1.14 read-only-buffer bug for the cross-check path.
    """
    arr = np.array(probs, dtype=np.float64, copy=True)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != n_outcomes:
        raise MetricError(f"probs must be (n, {n_outcomes}); got shape {arr.shape}.")
    if arr.shape[0] == 0:
        raise MetricError("probs is empty (n=0).")
    if not np.isfinite(arr).all():
        raise MetricError("probs contains non-finite values (NaN/inf).")
    if (arr < -1e-9).any():
        raise MetricError("probs contains negative probabilities.")
    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        bad = int(np.argmax(np.abs(row_sums - 1.0)))
        raise MetricError(
            f"probs rows must sum to 1 (±1e-6); row {bad} sums to {row_sums[bad]:.6f}."
        )
    return arr


def _as_outcomes(
    outcomes: Sequence[int] | np.ndarray, n: int, *, n_outcomes: int = _N_OUTCOMES
) -> np.ndarray:
    arr = np.asarray(outcomes, dtype=np.int64).reshape(-1)
    if arr.shape[0] != n:
        raise MetricError(f"outcomes length {arr.shape[0]} != number of forecasts {n}.")
    if (arr < 0).any() or (arr >= n_outcomes).any():
        raise MetricError(f"outcome indices must be in [0, {n_outcomes}).")
    return arr


def rps_array(
    probs: Sequence[Sequence[float]] | np.ndarray,
    outcomes: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Per-forecast Ranked Probability Score (ordinal).

    RPS = 1/(r-1) · Σ_{i=1}^{r-1} (Σ_{j≤i} p_j − Σ_{j≤i} e_j)² with r outcomes; e is the one-hot of
    the realized outcome. Lower is better. For r=3 this is the standard 1X2 RPS.
    """
    p = _as_prob_matrix(probs)
    n, r = p.shape
    o = _as_outcomes(outcomes, n, n_outcomes=r)
    onehot = np.zeros_like(p)
    onehot[np.arange(n), o] = 1.0
    cum_p = np.cumsum(p, axis=1)
    cum_e = np.cumsum(onehot, axis=1)
    # Sum the squared cumulative differences over the first r-1 thresholds (the last is always 0).
    sq = (cum_p[:, : r - 1] - cum_e[:, : r - 1]) ** 2
    return sq.sum(axis=1) / (r - 1)


def rps(
    probs: Sequence[Sequence[float]] | np.ndarray,
    outcomes: Sequence[int] | np.ndarray,
) -> float:
    """Mean RPS across forecasts (the headline scalar)."""
    return float(rps_array(probs, outcomes).mean())


def brier(
    probs: Sequence[Sequence[float]] | np.ndarray,
    outcomes: Sequence[int] | np.ndarray,
) -> float:
    """Mean multiclass Brier score: mean over forecasts of Σ_k (p_k − e_k)². Lower is better.

    Range [0, 2] for a 3-class problem (0 = perfect, 2 = confidently wrong).
    """
    p = _as_prob_matrix(probs)
    n, r = p.shape
    o = _as_outcomes(outcomes, n, n_outcomes=r)
    onehot = np.zeros_like(p)
    onehot[np.arange(n), o] = 1.0
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def log_loss(
    probs: Sequence[Sequence[float]] | np.ndarray,
    outcomes: Sequence[int] | np.ndarray,
    *,
    eps: float = 1e-15,
) -> float:
    """Mean multiclass log-loss (natural log): −mean(log p_true). Lower is better.

    Probabilities are clipped to [eps, 1] to keep a confident-and-wrong forecast finite.
    """
    p = _as_prob_matrix(probs)
    n, r = p.shape
    o = _as_outcomes(outcomes, n, n_outcomes=r)
    p_true = np.clip(p[np.arange(n), o], eps, 1.0)
    return float(-np.log(p_true).mean())


@dataclass(frozen=True)
class ReliabilityBin:
    """One reliability/calibration bin for a single outcome class."""

    lo: float  # bin lower edge (predicted prob)
    hi: float  # bin upper edge
    predicted: float  # mean predicted probability of forecasts in the bin
    observed: float  # observed frequency of the outcome in the bin
    n: int  # number of forecasts in the bin


def reliability_bins(
    probs: Sequence[Sequence[float]] | np.ndarray,
    outcomes: Sequence[int] | np.ndarray,
    *,
    outcome: int = HOME,
    n_bins: int = 10,
) -> list[ReliabilityBin]:
    """Equal-width reliability binning for ONE outcome class (WP7 §7 provisional: equal-width, 10 bins).

    For each bin of predicted P(outcome), report mean predicted prob, observed frequency of that
    outcome, and n. Empty bins are omitted (honest sparse-data handling). Used per-outcome to build
    the reliability diagram; ``contract_reliability_bins`` flattens this for the CalibrationReport.
    """
    if n_bins < 1:
        raise MetricError(f"n_bins must be >= 1; got {n_bins}.")
    p = _as_prob_matrix(probs)
    n, r = p.shape
    o = _as_outcomes(outcomes, n, n_outcomes=r)
    if not 0 <= outcome < r:
        raise MetricError(f"outcome {outcome} out of range [0, {r}).")

    pred = p[:, outcome]
    hit = (o == outcome).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize with right=False puts pred==1.0 in an out-of-range bin; clamp it into the last bin.
    idx = np.clip(np.digitize(pred, edges[1:-1], right=False), 0, n_bins - 1)

    out: list[ReliabilityBin] = []
    for b in range(n_bins):
        mask = idx == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        out.append(
            ReliabilityBin(
                lo=float(edges[b]),
                hi=float(edges[b + 1]),
                predicted=float(pred[mask].mean()),
                observed=float(hit[mask].mean()),
                n=cnt,
            )
        )
    return out


def expected_calibration_error(
    bins: Sequence[ReliabilityBin], *, min_per_bin: int = 1
) -> float:
    """ECE = Σ_b (n_b / N) · |observed_b − predicted_b|, over bins with n_b ≥ min_per_bin.

    Bins below ``min_per_bin`` are dropped (sparse-data honesty); N is the retained count. Returns 0.0
    if nothing is retained (caller decides whether that is a pass).
    """
    kept = [b for b in bins if b.n >= min_per_bin]
    total = sum(b.n for b in kept)
    if total == 0:
        return 0.0
    return float(sum(b.n * abs(b.observed - b.predicted) for b in kept) / total)


def contract_reliability_bins(
    probs: Sequence[Sequence[float]] | np.ndarray,
    outcomes: Sequence[int] | np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[tuple[float, float, int], ...]:
    """Flatten per-outcome reliability bins into the CalibrationReport ``reliability_bins`` shape.

    Each entry is ``(predicted, observed, n)`` aggregated across the three outcome classes (the
    diagram's points). Empty bins are omitted; the result is sorted by predicted prob for stable
    rendering / determinism.
    """
    p = _as_prob_matrix(probs)
    r = p.shape[1]
    flat: list[tuple[float, float, int]] = []
    for k in range(r):
        for b in reliability_bins(probs, outcomes, outcome=k, n_bins=n_bins):
            flat.append((b.predicted, b.observed, b.n))
    flat.sort(key=lambda t: t[0])
    return tuple(flat)


def ece_across_outcomes(
    probs: Sequence[Sequence[float]] | np.ndarray,
    outcomes: Sequence[int] | np.ndarray,
    *,
    n_bins: int = 10,
    min_per_bin: int = 1,
) -> float:
    """Mean ECE across the three outcome classes (a single calibration scalar for the gate)."""
    p = _as_prob_matrix(probs)
    r = p.shape[1]
    eces = [
        expected_calibration_error(
            reliability_bins(probs, outcomes, outcome=k, n_bins=n_bins), min_per_bin=min_per_bin
        )
        for k in range(r)
    ]
    return float(np.mean(eces)) if eces else 0.0
