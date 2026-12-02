"""Typed exception hierarchy for the tournament simulator. No silent failures (CLAUDE.md).

All subclass the WP0 ``ScoritoError`` (via ``ModelError``) so callers catching the shared error
still work. The qualification / Annex-C config is the #1 source of subtle bugs, so an internally
inconsistent config raises ``TournamentConfigError`` rather than silently falling back to an
arbitrary slotting.
"""

from __future__ import annotations

from scorito_contracts import ModelError

__all__ = [
    "TournamentError",
    "TournamentConfigError",
    "StrengthError",
    "SimulationError",
]


class TournamentError(ModelError):
    """Base for tournament-simulation failures (subclass of the WP0 ModelError/ScoritoError)."""


class TournamentConfigError(TournamentError):
    """The format / qualification config is malformed or internally inconsistent.

    Examples: not 12 groups of 4; a host not present in its group; the Annex-C slotting table does
    not cover an observed best-thirds combination; an empty tiebreaker list; a slot template that
    references an undefined group.
    """


class StrengthError(TournamentError):
    """A team strength is missing for a team that appears in the draw, or is non-finite/negative."""


class SimulationError(TournamentError):
    """The Monte-Carlo run could not produce a valid result (e.g. bracket did not resolve)."""
