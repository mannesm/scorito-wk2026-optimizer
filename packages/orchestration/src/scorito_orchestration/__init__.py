"""scorito_orchestration — the build-entry pipeline, CLI, and reproducibility snapshot."""

from __future__ import annotations

from .champion_market import (
    ChampionMarketError,
    champion_futures_from_outrights,
    resolve_outright_labels_to_martj42,
    team_refs_by_martj42,
)
from .contrarian import (
    ContrarianResult,
    build_champion_candidates,
    build_contrarian_entry,
    build_topscorer_candidate_slates,
)
from .errors import (
    ContrarianError,
    OddsJoinError,
    OrchestrationError,
    PipelineError,
    ReproduceError,
)
from .knockout import build_knockout_entry
from .odds_join import join_odds_to_fixtures
from .pipeline import PipelineArtifacts, PipelineResult, build_group_entry
from .reproduce import load_entry, snapshot, snapshot_contrarian, verify_entry
from .strengths import (
    calibrate_rating_scale,
    divergence_sim_vs_market,
    team_strengths_from_grids,
)

__all__ = [
    "build_group_entry",
    "build_knockout_entry",
    "build_contrarian_entry",
    "build_champion_candidates",
    "build_topscorer_candidate_slates",
    "PipelineResult",
    "PipelineArtifacts",
    "ContrarianResult",
    "join_odds_to_fixtures",
    "champion_futures_from_outrights",
    "resolve_outright_labels_to_martj42",
    "team_refs_by_martj42",
    "ChampionMarketError",
    "team_strengths_from_grids",
    "calibrate_rating_scale",
    "divergence_sim_vs_market",
    "snapshot",
    "snapshot_contrarian",
    "verify_entry",
    "load_entry",
    "OrchestrationError",
    "OddsJoinError",
    "PipelineError",
    "ReproduceError",
    "ContrarianError",
]
