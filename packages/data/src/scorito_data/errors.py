"""scorito_data error hierarchy — all subclass scorito_contracts errors. No silent failures.

Most data errors already exist in scorito_contracts.errors and are re-exported here so callers
have one import surface. Only PositionMappingError is new to this package.
"""

from __future__ import annotations

from scorito_contracts.errors import (
    CacheMissError,
    DataError,
    NetworkDisabledError,
    OddsBudgetExceededError,
    ScoritoError,
    TeamResolutionError,
    UpstreamSchemaError,
)


class PositionMappingError(DataError):
    """A squad position string could not be mapped to a Position (GK/DEF/MID/ATT).

    R8: a GK/DEF/MID/ATT misclass flips topscorer EV up to 4x, so we refuse to default to MID.
    """


class LLMError(DataError):
    """The runtime LLM (OpenRouter) failed: transport error, non-2xx, or unparseable response.

    No silent failures — a malformed/empty LLM response RAISES so a caller (enrichment) can skip the
    affected team rather than corrupt the crosswalk with garbage.
    """


class SourceError(DataError):
    """A measured-stats source (Understat / FBref) failed to fetch or parse.

    No silent failures — a transport error, non-2xx, blocked page, or an unexpected payload shape
    RAISES rather than yielding empty/fabricated metrics. Subclassed per source so a caller can
    distinguish (e.g. fall back from FBref to Understat) without string-matching messages.
    """


class UnderstatError(SourceError):
    """Understat (JSON API) fetch/parse failure: bad status, error envelope, or unexpected schema."""


class SetpieceMetricsMissingError(DataError):
    """player_setpiece_metrics.csv is missing; run scripts/fetch_setpiece_metrics.py."""


class FBrefError(SourceError):
    """FBref fetch failure (e.g. 403 Forbidden / rate-limited). FBref is currently blocked for us."""


__all__ = [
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
