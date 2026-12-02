"""scorito_data — idempotent cached ingest (martj42, The Odds API, Wikipedia squads).

The ONLY package that touches the network or the local cache. Loaders return scorito_contracts
types (FixtureDraw / OddsSnapshot / Player), never raw frames across the boundary.
"""

from __future__ import annotations

from .cache import CacheEntry, ParquetCache, cache_key
from .dependencies import get_logger, network_disabled, settings
from .errors import (
    CacheMissError,
    DataError,
    FBrefError,
    LLMError,
    NetworkDisabledError,
    OddsBudgetExceededError,
    PositionMappingError,
    ScoritoError,
    SetpieceMetricsMissingError,
    SourceError,
    TeamResolutionError,
    UnderstatError,
    UpstreamSchemaError,
)
from .fbref import probe_fbref
from .interface import DataSource, RawPayload
from .llm import (
    LLMClient,
    build_chat_request,
    parse_chat_response,
    parse_json_content,
)
from .martj42 import (
    HistoryFrames,
    build_fixture_draw,
    load_fixture_draw,
    load_history,
)
from .national_takers import FLAG_SOURCE as NATIONAL_CURATED_FLAG_SOURCE
from .national_takers import (
    CuratedFlagReview,
    NationalTakers,
    PenaltyTakerRow,
    ResolvedTaker,
    ResolveResult,
    TakerEntry,
    UnresolvedTaker,
    apply_curated_flags,
    build_penalty_taker_rows,
    conversion_for,
    emit_penalty_takers_csv,
    load_national_takers,
    resolve_takers,
    resolve_team_iso3,
)
from .odds import (
    OddsBudget,
    fetch_odds,
    fetch_outright_futures,
    fetch_scorer_odds,
    map_event_to_snapshot,
    map_scorer_event_to_snapshot,
    parse_outright_futures,
)
from .service import DataBundle, build_bundle
from .setpiece_metrics import (
    TRUSTED_CONFIDENCE,
    CrosswalkMatch,
    SquadPlayer,
    UnderstatPlayer,
    assemble_joined_table,
    build_crosswalk,
    coverage_report,
    load_setpiece_metrics,
    match_squad_player,
    normalize_name,
)
from .setpiece_reasoning import (
    FLAG_SOURCE,
    DossierPlayer,
    ReasonedFlag,
    ReasonedReviewRecord,
    TeamDossier,
    apply_reasoned_flags,
    build_reasoning_prompt,
    build_team_dossier,
    match_reasoned_to_player,
    parse_reasoning_response,
    reason_team_threats,
)
from .squads import load_squads, map_position, parse_squads_html, players_to_csv_rows
from .understat import (
    SituationGoals,
    fetch_player_season_stats,
    fetch_player_situation,
    parse_player_situation,
    parse_player_stats,
)

__all__ = [
    # cache
    "ParquetCache",
    "CacheEntry",
    "cache_key",
    # interface
    "DataSource",
    "RawPayload",
    # martj42
    "HistoryFrames",
    "load_fixture_draw",
    "build_fixture_draw",
    "load_history",
    # odds
    "OddsBudget",
    "fetch_odds",
    "fetch_outright_futures",
    "fetch_scorer_odds",
    "map_event_to_snapshot",
    "map_scorer_event_to_snapshot",
    "parse_outright_futures",
    # squads
    "load_squads",
    "parse_squads_html",
    "map_position",
    "players_to_csv_rows",
    # llm
    "LLMClient",
    "build_chat_request",
    "parse_chat_response",
    "parse_json_content",
    # set-piece / penalty threat reasoning (LLM reasons over MEASURED metrics)
    "TeamDossier",
    "DossierPlayer",
    "ReasonedFlag",
    "ReasonedReviewRecord",
    "build_team_dossier",
    "build_reasoning_prompt",
    "parse_reasoning_response",
    "reason_team_threats",
    "match_reasoned_to_player",
    "apply_reasoned_flags",
    "FLAG_SOURCE",
    # national curated penalty / set-piece takers (the authoritative "who")
    "NATIONAL_CURATED_FLAG_SOURCE",
    "NationalTakers",
    "TakerEntry",
    "ResolvedTaker",
    "UnresolvedTaker",
    "ResolveResult",
    "PenaltyTakerRow",
    "CuratedFlagReview",
    "load_national_takers",
    "resolve_team_iso3",
    "resolve_takers",
    "conversion_for",
    "build_penalty_taker_rows",
    "emit_penalty_takers_csv",
    "apply_curated_flags",
    # understat (measured set-piece / penalty threat metrics)
    "SituationGoals",
    "fetch_player_season_stats",
    "fetch_player_situation",
    "parse_player_stats",
    "parse_player_situation",
    # fbref (blocked; probe only)
    "probe_fbref",
    # setpiece metrics crosswalk
    "SquadPlayer",
    "UnderstatPlayer",
    "CrosswalkMatch",
    "normalize_name",
    "match_squad_player",
    "assemble_joined_table",
    "coverage_report",
    "build_crosswalk",
    "load_setpiece_metrics",
    "TRUSTED_CONFIDENCE",
    # service
    "DataBundle",
    "build_bundle",
    # deps
    "settings",
    "get_logger",
    "network_disabled",
    # errors
    "ScoritoError",
    "DataError",
    "NetworkDisabledError",
    "CacheMissError",
    "OddsBudgetExceededError",
    "UpstreamSchemaError",
    "TeamResolutionError",
    "PositionMappingError",
    "LLMError",
    "SourceError",
    "UnderstatError",
    "FBrefError",
    "SetpieceMetricsMissingError",
]
