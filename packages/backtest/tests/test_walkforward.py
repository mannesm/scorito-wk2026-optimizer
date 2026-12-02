"""Walk-forward + temporal-hygiene tests: strict date<D folds, the leakage tripwire, vs-market."""

from __future__ import annotations

from datetime import date

import pytest
from scorito_backtest import walkforward
from scorito_backtest.errors import EmptyDatasetError, TemporalLeakageError
from scorito_backtest.walkforward import MatchRecord

from .conftest import grid_from_matrix, make_record, poisson_grid


def _three_day_records() -> list[MatchRecord]:
    return [
        make_record("m1", "AAA", "BBB", date(2022, 1, 1), 1, 0),
        make_record("m2", "CCC", "DDD", date(2022, 1, 2), 0, 0),
        make_record("m3", "AAA", "CCC", date(2022, 1, 3), 2, 1),
        make_record("m4", "BBB", "DDD", date(2022, 1, 3), 0, 1),
    ]


def test_folds_train_strictly_before_test_date():
    recs = _three_day_records()
    seen = []
    for fold, train, test in walkforward.folds(recs):
        seen.append(fold)
        for tr in train:
            assert tr.match_date < fold.test_date  # the LOCKED invariant
        for te in test:
            assert te.match_date == fold.test_date
        if fold.train_max_date is not None:
            assert fold.train_max_date < fold.test_date
    # one fold per distinct test date (3 dates)
    assert [f.test_date for f in seen] == [date(2022, 1, 1), date(2022, 1, 2), date(2022, 1, 3)]
    # the first fold has an empty train set
    assert seen[0].n_train == 0 and seen[0].train_max_date is None
    # the last fold (1/3) has 2 test matches, trained on the first two days
    assert seen[-1].n_test == 2 and seen[-1].n_train == 2


def test_leakage_guard_raises_on_equal_dates():
    # The BLOCKING assertion: train_max on-or-after the test date is a leak (strict < required).
    with pytest.raises(TemporalLeakageError):
        walkforward._validate_no_leak_for_test(date(2022, 1, 3), date(2022, 1, 3))
    with pytest.raises(TemporalLeakageError):
        walkforward._validate_no_leak_for_test(date(2022, 1, 4), date(2022, 1, 3))
    # strictly-before is fine; empty train is vacuously fine.
    walkforward._validate_no_leak_for_test(date(2022, 1, 2), date(2022, 1, 3))
    walkforward._validate_no_leak_for_test(None, date(2022, 1, 3))


def test_corrupt_fixture_future_match_in_train_raises(monkeypatch):
    # A deliberately-corrupted fixture: a future-dated training match. We model the corruption the way
    # it would actually arise — a buggy splitter that fails to exclude a same-or-future-dated row — by
    # forcing the date partition to include a future row in an earlier fold's train, then asserting the
    # guard catches it. We patch the strict-< partition with a buggy <= partition to prove the tripwire.
    recs = _three_day_records()

    real_folds = walkforward.folds

    def buggy_folds(records, *, train_window_days=None):
        # Reproduce the splitter but with a <= bug so 1/3 trains on a 1/3 match (a real leak).
        ordered = sorted(records, key=lambda r: (r.match_date, r.match.match_id))
        for d in sorted({r.match_date for r in ordered}):
            train = [r for r in ordered if r.match_date <= d]  # BUG: <= leaks same-day
            train_max = max((r.match_date for r in train), default=None)
            walkforward._validate_no_leak_for_test(train_max, d)  # must raise here
            yield None, train, []

    monkeypatch.setattr(walkforward, "folds", buggy_folds)
    with pytest.raises(TemporalLeakageError):
        list(walkforward.folds(recs))
    monkeypatch.setattr(walkforward, "folds", real_folds)


def test_assert_no_leakage_clean_returns_fold_count():
    recs = _three_day_records()
    n = walkforward.assert_no_leakage(recs)
    assert n == 3  # three distinct test dates, none leaks


def test_empty_records_raises():
    with pytest.raises(EmptyDatasetError):
        list(walkforward.folds([]))


def test_evaluate_with_grids_predictor():
    recs = _three_day_records()
    grids = [
        poisson_grid("m2", 1.2, 1.2),
        poisson_grid("m3", 1.8, 0.6),
        poisson_grid("m4", 0.7, 1.4),
    ]
    predictor = walkforward.grids_predictor(grids)
    report, folds = walkforward.evaluate(recs, predictor, dataset="TOY")
    # m1 (first date) has no train -> skipped; m2/m3/m4 scored.
    assert report.n_matches == 3
    assert 0.0 <= report.rps <= 1.0
    assert report.reliability_bins  # populated
    assert report.vs_market_rps is None


def test_evaluate_missing_grid_raises_no_silent_zero():
    recs = _three_day_records()
    predictor = walkforward.grids_predictor([poisson_grid("m2", 1.0, 1.0)])  # missing m3/m4
    with pytest.raises(EmptyDatasetError):
        walkforward.evaluate(recs, predictor, dataset="TOY")


def test_evaluate_train_window_clamps():
    recs = _three_day_records()
    grids = [poisson_grid(m.match.match_id, 1.0, 1.0) for m in recs]
    predictor = walkforward.grids_predictor(grids)
    # window of 1 day: the 1/3 fold trains only on 1/2 (not 1/1).
    report, folds = walkforward.evaluate(recs, predictor, dataset="TOY", train_window_days=1)
    last = [f for f in folds if f.test_date == date(2022, 1, 3)][0]
    assert last.n_train == 1


def test_vs_market_reported_when_provided():
    recs = _three_day_records()
    grids = [poisson_grid(m.match.match_id, 1.0, 1.0) for m in recs]
    predictor = walkforward.grids_predictor(grids)
    market = {"m3": (0.6, 0.25, 0.15), "m4": (0.2, 0.3, 0.5)}
    report, _folds = walkforward.evaluate(recs, predictor, dataset="TOY", market_probs=market)
    assert report.vs_market_rps is not None


def test_paired_subset_metric_populated_over_same_covered_matches():
    """When market_probs is supplied, BOTH vs_market_rps and rps_market_subset are over the SAME set.

    The paired delta (rps_market_subset − vs_market_rps) must be finite, and the model-subset RPS must
    differ from the all-match rps because uncovered matches do not pollute it.
    """
    from scorito_backtest import metrics

    recs = _three_day_records()
    # model = a confident HOME forecast for every match (poisson favoring home)
    grids = [poisson_grid(m.match.match_id, 2.0, 0.5) for m in recs]
    predictor = walkforward.grids_predictor(grids)
    # market covers only m3 (a home win 2-1) and m4 (an away win 0-1); m2 is uncovered
    market = {"m3": (0.7, 0.2, 0.1), "m4": (0.7, 0.2, 0.1)}
    report, _folds = walkforward.evaluate(recs, predictor, dataset="TOY", market_probs=market)

    assert report.vs_market_rps is not None
    assert report.rps_market_subset is not None
    # the model-subset RPS is computed over EXACTLY m3+m4 (the covered set) with the model's own probs
    expected_subset = metrics.rps(
        [grids[i].home_draw_away() for i in (2, 3)],  # m3, m4 in _three_day_records order
        [recs[2].outcome, recs[3].outcome],
    )
    assert report.rps_market_subset == pytest.approx(expected_subset)
    # the paired delta is finite and well-defined
    delta = report.rps_market_subset - report.vs_market_rps
    assert delta == pytest.approx(report.rps_market_subset - report.vs_market_rps)
    # the all-match rps (over m2,m3,m4) generally differs from the covered-subset rps (m3,m4 only)
    assert report.rps != report.rps_market_subset


def test_paired_subset_none_when_no_market():
    recs = _three_day_records()
    grids = [poisson_grid(m.match.match_id, 1.0, 1.0) for m in recs]
    predictor = walkforward.grids_predictor(grids)
    report, _folds = walkforward.evaluate(recs, predictor, dataset="TOY")
    assert report.vs_market_rps is None
    assert report.rps_market_subset is None


def test_grids_predictor_returns_grid_vector():
    g = grid_from_matrix("x", [[0.5, 0.1], [0.2, 0.2]])
    predictor = walkforward.grids_predictor([g])
    rec = make_record("x", "A", "B", date(2022, 1, 1), 0, 0)
    vec = predictor(rec.match, [])
    assert abs(sum(vec) - 1.0) < 1e-9
