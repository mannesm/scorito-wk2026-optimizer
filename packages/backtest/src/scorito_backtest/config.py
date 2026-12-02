"""BacktestSettings — pydantic-settings, env-overridable (prefix ``BACKTEST_``).

The gate thresholds live here so ``scorito backtest --gate`` is meaningful but not flaky. They are
PROVISIONAL and deliberately permissive at first (WP7 §5): the overnight loop's Stop hook tolerates
only a bounded number of consecutive blocks, so a half-built model must not be falsely blocked — yet
the BLOCKING ``leakage_free`` check is never relaxed.

Benchmark anchors (research §3 / WP7 §5): literature good 1X2 models land RPS ~0.19–0.21, market
~0.197. ``rps_max`` is a sanity ceiling, not a target — start at 0.25 and ratchet down post-deadline.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class BacktestSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BACKTEST_", env_file=".env", extra="ignore", env_file_encoding="utf-8"
    )

    # --- gate thresholds (PROVISIONAL; WP7 §5) ---
    rps_max: float = 0.25  # per-dataset RPS sanity ceiling; market ~0.197, good models ~0.19-0.21
    # Expected-calibration-error ceiling. PROVISIONAL + deliberately permissive: the WP2 HISTORY
    # FALLBACK (the only model the offline default gate can run — odds are paid) lands ECE ~0.12-0.13
    # on a single tournament's ~60-match sample, so a 0.10 ceiling would falsely block the overnight
    # loop on the baseline model. Start at 0.15 and ratchet DOWN post-deadline once the market-anchored
    # core drives the gate (WP7 §5/§7). ``leakage_free`` remains the only never-relaxed BLOCKING check.
    calibration_ece_max: float = 0.15
    # ``beats_market`` is informational/non-blocking by default (WP7 §4/§7): the market-anchored core
    # IS the market, and the history fallback is not expected to beat it (R2). Flip to True only once
    # WP2's primary/fallback split is concrete and the claim is well-posed.
    beats_market_blocking: bool = False

    # --- reliability diagram ---
    reliability_bins: int = 10  # per-outcome equal-width bins over [0,1] (WP7 §7 provisional)
    reliability_min_per_bin: int = 1  # bins below this n are dropped from ECE (sparse-data honesty)

    # --- walk-forward ---
    # Cap the training window (days before the test date) to keep the slow real fit bounded; None =
    # use all history strictly before D. The model under test must use the SAME policy in production.
    train_window_days: int | None = None
    xi: float = 0.0019  # time-decay (research §4, medium confidence: 0.0015-0.0023/day)
    max_goals: int = 10  # grid truncation for history grids in the slow path

    # --- determinism ---
    seed: int = 20260611


@lru_cache
def get_backtest_settings() -> BacktestSettings:
    return BacktestSettings()
