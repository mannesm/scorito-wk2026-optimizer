"""scorito_contracts — shared types + the scoring objective. No heavy deps."""

from __future__ import annotations

from .crosswalk import load_players, load_teams, resolve_team
from .enums import Confidence, GridSource, MarketKey, Phase, Position, Region
from .errors import (
    CacheMissError,
    ConfigError,
    CrosswalkError,
    DataError,
    InversionError,
    ModelError,
    NetworkDisabledError,
    OddsBudgetExceededError,
    PlayerResolutionError,
    RuleNotVerifiedError,
    ScoritoError,
    TeamResolutionError,
    UnknownRulePathError,
    UpstreamSchemaError,
)
from .schemas import (
    CONTRACTS_VERSION,
    CalibrationReport,
    ChampionPick,
    DevigResult,
    Entry,
    FixtureDraw,
    GroupStandingProbs,
    Match,
    OddsQuote,
    OddsSnapshot,
    Player,
    RuleScoringResult,
    ScoreGrid,
    ScorelinePick,
    TeamRef,
    TopscorerPick,
)
from .scoring import KNOWN_RULE_PATHS, MatchPhasePoints, RuleValue, ScoringRules
from .settings import Settings, find_repo_root, get_settings

__all__ = [
    "CONTRACTS_VERSION",
    # enums
    "Confidence",
    "GridSource",
    "MarketKey",
    "Phase",
    "Position",
    "Region",
    # scoring
    "KNOWN_RULE_PATHS",
    "MatchPhasePoints",
    "RuleValue",
    "ScoringRules",
    # schemas
    "CalibrationReport",
    "ChampionPick",
    "DevigResult",
    "Entry",
    "FixtureDraw",
    "GroupStandingProbs",
    "Match",
    "OddsQuote",
    "OddsSnapshot",
    "Player",
    "RuleScoringResult",
    "ScoreGrid",
    "ScorelinePick",
    "TeamRef",
    "TopscorerPick",
    # crosswalk
    "load_players",
    "load_teams",
    "resolve_team",
    # settings
    "Settings",
    "find_repo_root",
    "get_settings",
    # errors
    "CacheMissError",
    "ConfigError",
    "CrosswalkError",
    "DataError",
    "InversionError",
    "ModelError",
    "NetworkDisabledError",
    "OddsBudgetExceededError",
    "PlayerResolutionError",
    "RuleNotVerifiedError",
    "ScoritoError",
    "TeamResolutionError",
    "UnknownRulePathError",
    "UpstreamSchemaError",
]
