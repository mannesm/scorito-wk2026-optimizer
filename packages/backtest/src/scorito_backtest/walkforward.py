"""Point-in-time WALK-FORWARD backtest — the central correctness machinery (WP7 §4, LOCKED).

For each test date ``D`` the training set is ``{m : m.date < D}`` (strict ``<`` at date granularity;
documented conservatism — a same-day earlier match never trains a same-day later one). Every fold
asserts ``train_max_date < test_date`` and raises :class:`TemporalLeakageError` otherwise. This
assertion is itself a gate check (``leakage_free``) and the one BLOCKING property that can never be
relaxed: it must be impossible to manufacture an out-of-sample edge by leaking future results.

This module is deliberately model-agnostic. Per-match 1X2 forecasts come from a callable
``predict(match, train_records) -> (p_home, p_draw, p_away)``. Two production wirings:

  * the FAST/fixture path injects precomputed ``ScoreGrid``s (no model fit) via
    :func:`grids_predictor` — used by the offline gate + the unit suite;
  * the SLOW path fits the WP2 history Dixon-Coles model per fold on ``train_records`` — used by the
    ``@pytest.mark.slow`` real-martj42 integration test and post-deadline full runs.

There is NO network and NO penaltyblog import here; the slow predictor is injected by the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import structlog
from scorito_contracts import CalibrationReport, Match, ScoreGrid

from . import metrics
from .errors import EmptyDatasetError, TemporalLeakageError
from .types import WalkForwardFold

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class MatchRecord:
    """A realized historical match: the minimum the splitter + scorer need.

    ``date`` drives the temporal split; ``home_score``/``away_score`` are the 120-min result (KO
    shootouts excluded — WP7 §4). ``neutral`` passes through to the model so home advantage is not
    falsely applied at neutral venues.
    """

    match: Match
    match_date: date
    home_score: int
    away_score: int
    neutral: bool = True

    @property
    def outcome(self) -> int:
        return metrics.outcome_index(self.home_score, self.away_score)


# A predictor maps (test match, the strictly-prior training records) -> a 1X2 probability vector.
Predictor = Callable[[Match, Sequence[MatchRecord]], tuple[float, float, float]]


def grids_predictor(grids: Sequence[ScoreGrid]) -> Predictor:
    """A FAST predictor backed by precomputed ScoreGrids (the fixture/offline-gate path).

    Looks up the grid by ``match_id`` and returns its ``home_draw_away()`` vector, ignoring the
    training records (the grids are frozen WP2 output). Raises if a test match has no grid — no
    silent zero (WP7 §3 ``Does NOT`` produce a misleadingly-passing verdict).
    """
    by_id = {g.match_id: g for g in grids}
    if len(by_id) != len(grids):
        raise EmptyDatasetError("Duplicate match_id among injected ScoreGrids.")

    def _predict(match: Match, _train: Sequence[MatchRecord]) -> tuple[float, float, float]:
        g = by_id.get(match.match_id)
        if g is None:
            raise EmptyDatasetError(
                f"No ScoreGrid for test match {match.match_id!r}; cannot predict (no silent zero)."
            )
        return g.home_draw_away()

    return _predict


def folds(
    records: Sequence[MatchRecord], *, train_window_days: int | None = None
) -> Iterator[tuple[WalkForwardFold, list[MatchRecord], list[MatchRecord]]]:
    """Yield point-in-time folds, one per distinct test date, oldest first.

    Each yields ``(fold_record, train_records, test_records)`` where ``train`` = all records strictly
    before the test date (optionally clamped to the last ``train_window_days``) and ``test`` = the
    records on the test date. Asserts ``train_max_date < test_date`` (raises ``TemporalLeakageError``).
    A fold with an empty training set is still yielded (``train_max_date=None``) so the caller can skip
    it — but the leakage invariant is vacuously satisfied, never violated.
    """
    if not records:
        raise EmptyDatasetError("folds() received no match records.")

    ordered = sorted(records, key=lambda r: (r.match_date, r.match.match_id))
    test_dates = sorted({r.match_date for r in ordered})

    for d in test_dates:
        train = [r for r in ordered if r.match_date < d]
        if train_window_days is not None:
            cutoff = d.toordinal() - train_window_days
            train = [r for r in train if r.match_date.toordinal() >= cutoff]
        test = [r for r in ordered if r.match_date == d]

        train_max = max((r.match_date for r in train), default=None)
        # The leakage tripwire (BLOCKING, always). Strict <.
        _validate_no_leak_for_test(
            train_max, d, detail=f"({len(train)} train rows for test date {d})"
        )

        fold = WalkForwardFold(
            test_date=d, n_train=len(train), n_test=len(test), train_max_date=train_max
        )
        yield fold, train, test


def _validate_no_leak_for_test(
    train_max: date | None, test_date: date, *, detail: str = ""
) -> None:
    """The single leakage assertion (extracted so it is directly unit-testable).

    Raises :class:`TemporalLeakageError` unless the training set's latest date is strictly before the
    test date (or the training set is empty). BLOCKING, always — never relaxed.
    """
    if train_max is not None and not (train_max < test_date):
        raise TemporalLeakageError(train_max, test_date, detail=detail)


def assert_no_leakage(
    records: Sequence[MatchRecord], *, train_window_days: int | None = None
) -> int:
    """Run the full walk-forward split purely for its side-effect: assert no fold leaks.

    Returns the number of folds checked. The overnight gate uses this as the ``leakage_free`` proof
    over a corrupted-fixture run (acceptance #1): a future-dated training match makes it raise.
    """
    n = 0
    for _fold, _train, _test in folds(records, train_window_days=train_window_days):
        n += 1
    return n


def evaluate(
    records: Sequence[MatchRecord],
    predictor: Predictor,
    *,
    dataset: str,
    train_window_days: int | None = None,
    n_bins: int = 10,
    min_per_bin: int = 1,
    market_probs: dict[str, tuple[float, float, float]] | None = None,
) -> tuple[CalibrationReport, list[WalkForwardFold]]:
    """Run the walk-forward, score RPS/Brier/log-loss/reliability vs realized results.

    Returns the :class:`CalibrationReport` plus the per-fold audit records. ``market_probs`` (de-vigged
    pre-kickoff odds keyed by ``match_id``) is OPTIONAL — when supplied for ≥1 test match it populates
    BOTH ``vs_market_rps`` (the MARKET RPS over the COVERED matches) AND ``rps_market_subset`` (the
    MODEL RPS over the SAME covered matches), so a FAIR paired delta exists over identical match_ids
    (reports ``n`` honestly, never a silent zero); when absent both are ``None`` (WP7 §3 / acceptance
    #3). The paired delta logged is ``rps_market_subset − vs_market_rps`` (model − market; <0 means the
    model beats the market on the covered set).
    """
    probs: list[tuple[float, float, float]] = []
    outs: list[int] = []
    mkt_probs: list[tuple[float, float, float]] = []
    mkt_outs: list[int] = []
    model_probs_covered: list[tuple[float, float, float]] = []  # MODEL probs on the SAME covered set
    used_folds: list[WalkForwardFold] = []

    for fold, train, test in folds(records, train_window_days=train_window_days):
        used_folds.append(fold)
        if not train:
            # No prior data to train/calibrate on — cannot fairly predict this date; skip (no leak).
            log.info("walkforward.skip_empty_train", dataset=dataset, test_date=str(fold.test_date))
            continue
        for rec in test:
            p = predictor(rec.match, train)
            _validate_vec(p, rec.match.match_id)
            probs.append(p)
            outs.append(rec.outcome)
            if market_probs is not None and rec.match.match_id in market_probs:
                mkt_probs.append(market_probs[rec.match.match_id])
                mkt_outs.append(rec.outcome)
                # the MODEL forecast on the SAME match — paired partner for a fair comparison
                model_probs_covered.append(p)

    if not probs:
        raise EmptyDatasetError(
            f"Dataset {dataset!r}: no test matches had a non-empty training history; "
            "nothing to score (check the record dates / window)."
        )

    p_arr = np.array(probs, dtype=np.float64)
    o_arr = np.array(outs, dtype=np.int64)

    vs_market: float | None = None
    rps_market_subset: float | None = None
    if mkt_probs:
        # PAIRED comparison over the COVERED test matches only (identical match_ids, reports n
        # honestly). vs_market_rps = market RPS; rps_market_subset = MODEL RPS over the same matches.
        m_o = np.array(mkt_outs, dtype=np.int64)
        vs_market = metrics.rps(np.array(mkt_probs, dtype=np.float64), m_o)
        rps_market_subset = metrics.rps(np.array(model_probs_covered, dtype=np.float64), m_o)
        log.info(
            "walkforward.vs_market",
            dataset=dataset,
            n_market=len(mkt_probs),
            vs_market_rps=vs_market,
            rps_model_subset=rps_market_subset,
            paired_delta=rps_market_subset - vs_market,  # model − market (<0 = model wins)
        )

    report = CalibrationReport(
        dataset=dataset,
        n_matches=len(probs),
        rps=metrics.rps(p_arr, o_arr),
        brier=metrics.brier(p_arr, o_arr),
        log_loss=metrics.log_loss(p_arr, o_arr),
        reliability_bins=metrics.contract_reliability_bins(p_arr, o_arr, n_bins=n_bins),
        vs_market_rps=vs_market,
        rps_market_subset=rps_market_subset,
    )
    log.info(
        "walkforward.report",
        dataset=dataset,
        n=report.n_matches,
        rps=report.rps,
        brier=report.brier,
        log_loss=report.log_loss,
    )
    return report, used_folds


def _validate_vec(p: tuple[float, float, float], match_id: str) -> None:
    if len(p) != 3:
        raise EmptyDatasetError(f"Predictor returned a non-3 vector for {match_id!r}: {p!r}.")
    s = sum(p)
    if not (abs(s - 1.0) <= 1e-6) or any((x < -1e-9) for x in p):
        raise EmptyDatasetError(
            f"Predictor returned an invalid 1X2 vector for {match_id!r}: {p!r} (sum={s:.6f})."
        )
