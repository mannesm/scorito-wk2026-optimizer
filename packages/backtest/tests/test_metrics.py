"""Metric unit tests: RPS pinned to a closed-form value + pb.metrics; Brier/log-loss; reliability."""

from __future__ import annotations

import numpy as np
import pytest
from scorito_backtest import metrics
from scorito_backtest.errors import MetricError


def test_rps_hand_computed_home():
    # probs [0.5,0.3,0.2], actual = HOME (idx 0).
    # cum p = [0.5,0.8], cum e = [1,1]; (0.5-1)^2 + (0.8-1)^2 = 0.25+0.04 = 0.29; /(r-1)=2 -> 0.145
    val = metrics.rps([[0.5, 0.3, 0.2]], [metrics.HOME])
    assert val == pytest.approx(0.145, abs=1e-12)


def test_rps_hand_computed_away():
    # away (idx 2): cum e = [0,0]; (0.5)^2 + (0.8)^2 = 0.25+0.64=0.89 /2 = 0.445
    val = metrics.rps([[0.5, 0.3, 0.2]], [metrics.AWAY])
    assert val == pytest.approx(0.445, abs=1e-12)


def test_rps_perfect_forecast_is_zero():
    assert metrics.rps([[1.0, 0.0, 0.0]], [metrics.HOME]) == pytest.approx(0.0, abs=1e-12)


def test_rps_rewards_sharper_correct_over_diffuse():
    # Both forecasts pick HOME as the winner; the sharper one should score LOWER (better) RPS.
    sharp = metrics.rps([[0.8, 0.15, 0.05]], [metrics.HOME])
    diffuse = metrics.rps([[0.4, 0.33, 0.27]], [metrics.HOME])
    assert sharp < diffuse


def test_rps_matches_pb():
    pb_metrics = pytest.importorskip("penaltyblog.metrics")
    rng = np.random.default_rng(7)
    raw = rng.random((50, 3)) + 0.05
    probs = raw / raw.sum(axis=1, keepdims=True)
    outcomes = rng.integers(0, 3, size=50)
    ours = metrics.rps_array(probs, outcomes)
    theirs = pb_metrics.rps_array(np.ascontiguousarray(probs), np.ascontiguousarray(outcomes))
    np.testing.assert_allclose(ours, theirs, atol=1e-12)
    assert metrics.rps(probs, outcomes) == pytest.approx(float(theirs.mean()), abs=1e-12)


def test_brier_hand_computed():
    # probs [0.7,0.2,0.1], actual HOME: (0.7-1)^2 + 0.2^2 + 0.1^2 = 0.09+0.04+0.01 = 0.14
    assert metrics.brier([[0.7, 0.2, 0.1]], [metrics.HOME]) == pytest.approx(0.14, abs=1e-12)


def test_log_loss_hand_computed():
    # actual HOME with p=0.5 -> -ln(0.5)
    assert metrics.log_loss([[0.5, 0.3, 0.2]], [metrics.HOME]) == pytest.approx(-np.log(0.5), abs=1e-12)


def test_outcome_index():
    assert metrics.outcome_index(2, 0) == metrics.HOME
    assert metrics.outcome_index(1, 1) == metrics.DRAW
    assert metrics.outcome_index(0, 3) == metrics.AWAY


def test_metric_rejects_non_sum_one():
    with pytest.raises(MetricError):
        metrics.rps([[0.5, 0.3, 0.3]], [metrics.HOME])


def test_metric_rejects_bad_shape():
    with pytest.raises(MetricError):
        metrics.rps([[0.5, 0.5]], [0])


def test_metric_rejects_nan():
    with pytest.raises(MetricError):
        metrics.brier([[float("nan"), 0.5, 0.5]], [metrics.HOME])


def test_reliability_bins_perfectly_calibrated():
    # Construct a perfectly-calibrated HOME forecaster: in a bin centered ~0.7, exactly 70% are home.
    # 10 forecasts at p_home=0.7; 7 home, 3 not -> observed=0.7, predicted=0.7.
    probs = [[0.7, 0.2, 0.1]] * 10
    outs = [metrics.HOME] * 7 + [metrics.DRAW] * 3
    bins = metrics.reliability_bins(probs, outs, outcome=metrics.HOME, n_bins=10)
    assert len(bins) == 1
    b = bins[0]
    assert b.n == 10
    assert b.predicted == pytest.approx(0.7, abs=1e-12)
    assert b.observed == pytest.approx(0.7, abs=1e-12)
    assert metrics.expected_calibration_error(bins) == pytest.approx(0.0, abs=1e-12)


def test_reliability_bins_detects_miscalibration():
    # Forecaster says 0.7 home but only 30% are home -> ECE ~ 0.4.
    probs = [[0.7, 0.2, 0.1]] * 10
    outs = [metrics.HOME] * 3 + [metrics.DRAW] * 7
    bins = metrics.reliability_bins(probs, outs, outcome=metrics.HOME, n_bins=10)
    assert metrics.expected_calibration_error(bins) == pytest.approx(0.4, abs=1e-9)


def test_reliability_bins_empty_bins_omitted():
    # All forecasts in one bin -> exactly one non-empty bin out of 10.
    probs = [[0.25, 0.5, 0.25]] * 5
    outs = [metrics.DRAW] * 5
    bins = metrics.reliability_bins(probs, outs, outcome=metrics.HOME, n_bins=10)
    assert len(bins) == 1


def test_contract_reliability_bins_shape_and_sorted():
    rng = np.random.default_rng(3)
    raw = rng.random((40, 3)) + 0.05
    probs = raw / raw.sum(axis=1, keepdims=True)
    outs = rng.integers(0, 3, size=40)
    flat = metrics.contract_reliability_bins(probs, outs, n_bins=10)
    assert all(len(t) == 3 for t in flat)
    assert list(flat) == sorted(flat, key=lambda t: t[0])
    assert sum(n for (_p, _o, n) in flat) == 3 * 40  # every forecast contributes to each outcome curve
