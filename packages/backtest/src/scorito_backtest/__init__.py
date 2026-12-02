"""scorito_backtest (WP7) — point-in-time walk-forward backtest, RPS/Brier/reliability metrics,
rule-scoring against the verified Scorito rules, and the deterministic overnight gate.

RPS is the headline metric (ordinal). The walk-forward refuses to leak future results
(:class:`TemporalLeakageError`). The gate is offline + deterministic (no network, no penaltyblog).
"""

from __future__ import annotations

from .config import BacktestSettings, get_backtest_settings
from .datasets import KNOWN_WINDOWS, TournamentWindow, build_datasets
from .errors import (
    BacktestError,
    EmptyDatasetError,
    MetricError,
    ResultJoinError,
    TemporalLeakageError,
)
from .gate import backtest_gate, build_checks
from .interface import Backtester, Gate, RuleScorer
from .metrics import (
    AWAY,
    DRAW,
    HOME,
    ReliabilityBin,
    brier,
    contract_reliability_bins,
    ece_across_outcomes,
    expected_calibration_error,
    log_loss,
    outcome_index,
    reliability_bins,
    rps,
    rps_array,
)
from .reliability_diagram import render_reliability_svg
from .rule_scoring import RealizedResults, rank_group, score_entry
from .service import N1_DISCLAIMER, BacktestService, Dataset
from .types import BacktestVerdict, ThresholdCheck, WalkForwardFold
from .walkforward import MatchRecord, Predictor, evaluate, folds, grids_predictor

__all__ = [
    # config
    "BacktestSettings",
    "get_backtest_settings",
    # metrics
    "HOME",
    "DRAW",
    "AWAY",
    "ReliabilityBin",
    "brier",
    "contract_reliability_bins",
    "ece_across_outcomes",
    "expected_calibration_error",
    "log_loss",
    "outcome_index",
    "reliability_bins",
    "rps",
    "rps_array",
    # walk-forward
    "MatchRecord",
    "Predictor",
    "evaluate",
    "folds",
    "grids_predictor",
    # rule scoring
    "RealizedResults",
    "rank_group",
    "score_entry",
    # gate + types
    "backtest_gate",
    "build_checks",
    "BacktestVerdict",
    "ThresholdCheck",
    "WalkForwardFold",
    # diagram
    "render_reliability_svg",
    # service
    "BacktestService",
    "Dataset",
    "N1_DISCLAIMER",
    # datasets (runnable martj42 gate)
    "KNOWN_WINDOWS",
    "TournamentWindow",
    "build_datasets",
    # interfaces
    "Backtester",
    "Gate",
    "RuleScorer",
    # errors
    "BacktestError",
    "EmptyDatasetError",
    "MetricError",
    "ResultJoinError",
    "TemporalLeakageError",
]
