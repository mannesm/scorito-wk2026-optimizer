"""MatchModelSettings — pydantic-settings, env-overridable.

Values are PROVISIONAL per the WP2 spec; ``fixed_rho`` is the single globally-fixed Dixon-Coles
correlation (ADR-0008): never freed per match. Pin its value once from a martj42 fit.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

# Default fixed Dixon-Coles rho (research §4: "~-0.13 from history"; medium confidence).
RHO: float = -0.13


class MatchModelSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MATCH_MODEL_", env_file=".env", extra="ignore", env_file_encoding="utf-8"
    )

    fixed_rho: float = RHO
    max_goals: int = 10
    devig_method: str = "multiplicative"
    time_decay_xi: float = 0.0019

    grid_sum_tol: float = 1e-9
    # Dixon-Coles with a fixed rho has only 2 DoF (lambda, mu). We IDENTIFY (lambda, mu) from the 1X2
    # split (2 independent DoF), which is the EV-dominant target and reproduces ~exactly (typically
    # <0.005, verified to 0.0036 on the live fixture). P(over) is a LOW-WEIGHT (0.15) secondary signal
    # in invert.py — its line varies (2.25/2.5/2.75) and it cannot be jointly satisfied with the 1X2 at
    # fixed rho — so its closed-loop residual is looser by design. (Resolves WP2 §7 + adversarial #3.)
    reproduce_tol: float = 3.5e-2  # 1X2 split; ~0.03 worst case = irreducible fixed-rho draw error
    reproduce_tol_totals: float = 4e-2  # P(over) at the served line (equal-weighted; typically <0.01)
    solve_tol: float = 1e-12  # least_squares residual ftol/xtol target

    standings_method: str = "enumerate"  # "enumerate" | "simulate"
    standings_goal_cap: int = 6  # per-side cap for enumeration (captures ~all mass)
    # Enumeration is over the joint of 6 matches; cap each match's support to its top-k most-probable
    # scorelines covering >= standings_mass_threshold of the mass (renormalized), so the joint stays
    # tractable (~k^6). Real DC grids put ~all mass in the low-score cells.
    standings_max_scorelines: int = 8
    standings_mass_threshold: float = 0.97
    standings_sim_draws: int = 100_000
    standings_seed: int = 1729

    history_min_matches: int = 8

    # Preferred bookmaker for de-vig selection; falls back to median across books.
    preferred_bookmaker: str = "pinnacle"


@lru_cache
def get_match_model_settings() -> MatchModelSettings:
    return MatchModelSettings()
