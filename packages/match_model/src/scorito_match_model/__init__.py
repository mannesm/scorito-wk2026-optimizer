"""scorito_match_model (WP2) — universal per-match ScoreGrid + group standings.

Market-primary (de-vig → Dixon-Coles inversion at a single globally-fixed ρ) with a penaltyblog
Dixon-Coles history fallback. Objective-agnostic: emits probabilities only (no Scorito points).
"""

from __future__ import annotations

from .config import RHO, MatchModelSettings, get_match_model_settings
from .devig import devig, devig_books_used, devig_outrights
from .errors import (
    DevigError,
    GridNormalizationError,
    HistoryFitError,
    InversionError,
    MatchModelError,
    ReproductionError,
    StandingsError,
)
from .extra_time import to_after_extra_time
from .history import HistoryModel
from .interface import MatchProbabilityProvider
from .invert import (
    build_market_grid,
    dixon_coles_matrix,
    grid_from_devig,
    invert_to_lambdas,
)
from .service import MatchModelService, standings_from_team_grids
from .standings import group_standings

__all__ = [
    "RHO",
    "MatchModelSettings",
    "get_match_model_settings",
    # devig
    "devig",
    "devig_books_used",
    "devig_outrights",
    # invert
    "build_market_grid",
    "dixon_coles_matrix",
    "grid_from_devig",
    "invert_to_lambdas",
    # knockout extra-time grid transform
    "to_after_extra_time",
    # history
    "HistoryModel",
    # standings
    "group_standings",
    "standings_from_team_grids",
    # service / interface
    "MatchModelService",
    "MatchProbabilityProvider",
    # errors
    "DevigError",
    "GridNormalizationError",
    "HistoryFitError",
    "InversionError",
    "MatchModelError",
    "ReproductionError",
    "StandingsError",
]
