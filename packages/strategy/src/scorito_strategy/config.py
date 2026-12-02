"""StrategySettings — pydantic-settings, env-overridable (prefix ``STRATEGY_``).

All knobs are deterministic; assembly is offline + pure. ``objective`` selects the swappable
objective (``ev_points`` MVP, ``expected_rank`` default per ADR-0009, ``p_win`` upside stub).
``pool_profile`` clamps the contrarian-leverage magnitude (``national`` is mild, ``subleague``
unlocks aggressive contrarianism — see WP6 spec §4 / R-OBJ).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class StrategySettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="STRATEGY_", env_file=".env", extra="ignore", env_file_encoding="utf-8"
    )

    # --- provisional-rules gate (R1 / ADR-0005) ---
    strict_rules: bool = True

    # --- objective selection (ADR-0009: expected_rank default) ---
    objective: Literal["ev_points", "expected_rank", "p_win"] = "expected_rank"

    # --- contrarian leverage (upside; clamped by pool_profile) ---
    # national: a 1M+ tiered-prize pool where literal P(win) is near-hopeless -> mild leverage.
    # subleague: a <50-entrant pool where aggressive contrarianism pays (Clair & Letscher 2007).
    pool_profile: Literal["national", "subleague"] = "national"
    # 0.0 = pure EV (no tilt); 1.0 = the configured max for the active pool_profile.
    leverage: float = 0.0

    # --- numeric tolerances ---
    ev_consistency_tol: float = 1e-6


@lru_cache
def get_strategy_settings() -> StrategySettings:
    return StrategySettings()
