"""ScorelinesSettings — pydantic-settings, env-overridable (prefix ``SCORELINES_``).

All knobs are deterministic; the optimizer is offline + pure. ``coupling_mode`` selects the
stage-2 standings coupler; ``off`` ships the deadline-safe naive picks.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class ScorelinesSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SCORELINES_", env_file=".env", extra="ignore", env_file_encoding="utf-8"
    )

    # --- provisional-rules gate (R1 / ADR-0005) ---
    strict_rules: bool = True

    # --- EV / candidate search ---
    top_alternatives_k: int = 3
    # Bound the candidate (pick) search for speed; None = every grid cell is a candidate.
    # The EV *sum* always ranges over the FULL grid regardless of this clamp.
    candidate_clamp_max_goals: int | None = 6
    grid_sum_tol: float = 1e-6

    # --- stage-2 standings coupling ---
    coupling_mode: Literal["off", "local_search"] = "local_search"
    # Candidates considered per match during local search = the match's top-k EV scorelines.
    coupling_candidates_k: int = 4
    local_search_iters: int = 200
    # Accept a swap only if it improves TOTAL EV by more than this (guards float churn).
    coupling_min_improvement: float = 1e-9


@lru_cache
def get_scorelines_settings() -> ScorelinesSettings:
    return ScorelinesSettings()
