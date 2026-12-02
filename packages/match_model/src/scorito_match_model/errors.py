"""Typed exception hierarchy for the match model. No silent failures (CLAUDE.md).

All subclass the WP0 ``ScoritoError``; ``InversionError`` is re-used from contracts so callers
catching the shared error still work. The remaining errors subclass ``MatchModelError`` which
itself extends ``ModelError`` from contracts.
"""

from __future__ import annotations

from scorito_contracts import InversionError, ModelError

__all__ = [
    "MatchModelError",
    "DevigError",
    "InversionError",
    "GridNormalizationError",
    "ReproductionError",
    "HistoryFitError",
    "StandingsError",
]


class MatchModelError(ModelError):
    """Base for match-model failures (subclass of the WP0 ModelError/ScoritoError)."""


class DevigError(MatchModelError):
    """The odds book is missing or degenerate (e.g. no TOTALS quote, no 1X2 draw)."""


class GridNormalizationError(MatchModelError):
    """A built grid does not sum to 1 within tolerance (never silently renormalized past tol)."""


class ReproductionError(InversionError):
    """The grid does not reproduce the input de-vigged 1X2 / P(over 2.5) within reproduce_tol.

    Subclass of InversionError: a failed reproduction *is* a failed inversion from the
    caller's point of view, and the closed-loop check is part of the solve contract.
    """


class HistoryFitError(MatchModelError):
    """penaltyblog fit failed or there is insufficient history for a team."""


class StandingsError(MatchModelError):
    """Group-standings computation failed (bad grid set, missing teams, mismatched group)."""
