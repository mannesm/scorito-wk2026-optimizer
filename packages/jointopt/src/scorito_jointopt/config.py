"""JointOptSettings — pydantic-settings, env-overridable (prefix ``JOINTOPT_``).

All knobs are deterministic; the optimizer is offline + pure given the universe sample + field priors.
``objective`` selects the swappable functional J; ``pool_profile`` drives the leverage clamp (the
national pool gets a tighter clamp than a tiny subleague, ADR-0012). ``n_opponents`` sizes the synthetic
field. ``candidate_k`` is the per-match top-k EV candidate width the local search explores.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class JointOptSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="JOINTOPT_", env_file=".env", extra="ignore", env_file_encoding="utf-8"
    )

    # --- provisional-rules gate (R1 / ADR-0005): refuse to score on a provisional value we depend on ---
    strict_rules: bool = True

    # --- the swappable functional + pool regime ---
    objective: Literal["ev", "p_win", "e_prize"] = "ev"
    pool_profile: Literal["national", "subleague"] = "national"

    # --- field / opponents (ADR-0013) ---
    n_opponents: int = 200

    # --- local search ---
    # per-match candidate width: the top-k EV scorelines the search may swap to.
    candidate_k: int = 4
    local_search_iters: int = 50
    # accept a move iff J improves by MORE than this many Monte-Carlo SEs (so noise can't drive a move).
    accept_se_multiple: float = 1.0
    # whether to search scorelines / topscorers / champion (champion-only MVP = scorelines+topscorers off).
    optimize_scorelines: bool = True
    optimize_topscorers: bool = True
    optimize_champion: bool = True

    # --- leverage clamp (directional cap on how far p_win/e_prize may deviate from EV) ---
    # max fraction of decision variables the contrarian search may flip away from the EV warm start.
    leverage_cap_national: float = 0.15
    leverage_cap_subleague: float = 0.50

    # --- RNG ---
    seed: int = 0
    crn: bool = True

    def leverage_cap(self) -> float:
        """The active leverage clamp for the configured pool profile."""
        if self.pool_profile == "subleague":
            return self.leverage_cap_subleague
        return self.leverage_cap_national


@lru_cache
def get_jointopt_settings() -> JointOptSettings:
    return JointOptSettings()
