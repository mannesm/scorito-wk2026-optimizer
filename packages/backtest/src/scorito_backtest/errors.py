"""Typed exception hierarchy for WP7 backtest. No silent failures (CLAUDE.md).

All subclass the WP0 ``ScoritoError`` so callers catching the shared base still work.
``TemporalLeakageError`` is the central correctness tripwire: the walk-forward splitter raises it
the instant any training match is dated on-or-after the test date (it must NEVER be possible to
manufacture an out-of-sample edge by leaking future results — WP7 §4).
"""

from __future__ import annotations

from scorito_contracts import ScoritoError

__all__ = [
    "BacktestError",
    "TemporalLeakageError",
    "MarketLeakageError",
    "EmptyDatasetError",
    "MetricError",
    "ResultJoinError",
]


class BacktestError(ScoritoError):
    """Base for WP7 backtest failures."""


class TemporalLeakageError(BacktestError):
    """A training fold contains a match dated on-or-after its test date (look-ahead leakage).

    BLOCKING, always. Carries ``train_max_date`` / ``test_date`` for the audit trail.
    """

    def __init__(self, train_max_date: object, test_date: object, detail: str = "") -> None:
        self.train_max_date = train_max_date
        self.test_date = test_date
        msg = (
            f"Temporal leakage: train_max_date={train_max_date!r} is not strictly before "
            f"test_date={test_date!r}."
        )
        if detail:
            msg = f"{msg} {detail}"
        super().__init__(msg)


class MarketLeakageError(BacktestError):
    """A market-baseline odds snapshot is dated on-or-after the match kickoff (post-result leakage).

    BLOCKING, always. The vs-market baseline MUST be built from STRICTLY pre-kickoff odds (WP7 §4); a
    snapshot at/after kickoff prices a settled or in-play result and would leak the outcome into
    ``vs_market_rps`` / ``rps_market_subset``. Carries the snapshot + kickoff instants for the audit.
    """

    def __init__(self, snapshot_instant: object, kickoff: object, detail: str = "") -> None:
        self.snapshot_instant = snapshot_instant
        self.kickoff = kickoff
        msg = (
            f"Market leakage: odds snapshot {snapshot_instant!r} is not strictly before kickoff "
            f"{kickoff!r} (the vs-market baseline must be pre-kickoff)."
        )
        if detail:
            msg = f"{msg} {detail}"
        super().__init__(msg)


class EmptyDatasetError(BacktestError):
    """A dataset/fold has no usable matches after filtering (NA scores, unresolved teams)."""


class MetricError(BacktestError):
    """A metric was asked to score malformed probabilities/outcomes (bad shape, NaN, non-sum-1)."""


class ResultJoinError(BacktestError):
    """A predicted match could not be joined to a realized result (missing/ambiguous result row)."""
