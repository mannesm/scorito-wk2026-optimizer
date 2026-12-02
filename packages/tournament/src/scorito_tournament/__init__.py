"""scorito_tournament (WP5) — strength-draw Monte-Carlo of the full WC2026 48-team bracket.

Produces per-team P(champion) and P(reach phase) with Monte-Carlo bands, expected group standings,
and a ``ChampionPick`` helper (with a market-futures fallback). UPSIDE tier: not on the 11 June
group-stage critical path; the champion can fall back to market futures elsewhere.
"""

from __future__ import annotations

from .errors import (
    SimulationError,
    StrengthError,
    TournamentConfigError,
    TournamentError,
)
from .format_2026 import (
    GROUP_LETTERS,
    KO_PHASES,
    N_BEST_THIRDS,
    ThirdsSlotting,
    TournamentFormat,
    load_format,
)
from .interface import ProbBand, TournamentForecast, TournamentSimulator
from .service import (
    DEFAULT_N_SIMS,
    MonteCarloTournament,
    best_champion_pick_from_forecast,
    champion_pick_from_forecast,
    champion_pick_from_market,
)
from .simulate import (
    RichUniverse,
    SimUniverse,
    rank_best_thirds,
    rank_group,
    simulate_one,
    simulate_one_rich,
)
from .strengths import (
    BASE_GOALS,
    DEFAULT_STRENGTH_SIGMA,
    TeamStrength,
    expected_goals,
    sample_scoreline,
)

__all__ = [
    # errors
    "TournamentError",
    "TournamentConfigError",
    "StrengthError",
    "SimulationError",
    # format
    "GROUP_LETTERS",
    "KO_PHASES",
    "N_BEST_THIRDS",
    "TournamentFormat",
    "ThirdsSlotting",
    "load_format",
    # interface
    "ProbBand",
    "TournamentForecast",
    "TournamentSimulator",
    # strengths
    "TeamStrength",
    "BASE_GOALS",
    "DEFAULT_STRENGTH_SIGMA",
    "expected_goals",
    "sample_scoreline",
    # simulate
    "SimUniverse",
    "RichUniverse",
    "simulate_one",
    "simulate_one_rich",
    "rank_group",
    "rank_best_thirds",
    # service
    "MonteCarloTournament",
    "DEFAULT_N_SIMS",
    "champion_pick_from_forecast",
    "best_champion_pick_from_forecast",
    "champion_pick_from_market",
]
