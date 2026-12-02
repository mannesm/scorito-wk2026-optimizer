"""Typed exception hierarchy for WP9 jointopt. No silent failures (CLAUDE.md).

All subclass the WP0 ``ScoritoError`` so callers catching the shared base still work. The win-oriented
objectives are *undefined* without a field of opponents, so asking for ``p_win`` / ``e_prize`` with no
field raises :class:`FieldRequiredError` rather than silently degrading to EV (ADR-0012 §4 / WP9 AC5).
"""

from __future__ import annotations

from scorito_contracts import RuleNotVerifiedError, ScoritoError

__all__ = [
    "JointOptError",
    "ProvisionalRulesError",
    "FieldRequiredError",
    "UnknownObjectiveError",
    "ScoringShareError",
    "UniverseScoringError",
    "MissingGroupTeamsError",
    "OptimizerError",
]


class JointOptError(ScoritoError):
    """Base for WP9 joint-optimizer failures."""


class ProvisionalRulesError(RuleNotVerifiedError, JointOptError):
    """A used scoring value is still ``provisional`` and the optimizer is strict.

    Subclasses the contract ``RuleNotVerifiedError`` (so the shared gate semantics carry through) *and*
    ``JointOptError`` (so ``except JointOptError`` catches it). Carries the offending dotted rule paths
    on ``.provisional_paths``.
    """


class FieldRequiredError(JointOptError):
    """``p_win`` / ``e_prize`` was requested with no field of opponents.

    ``P(rank=1)`` is defined RELATIVE to the other entrants; with no field it is undefined. We refuse
    rather than silently fall back to EV (ADR-0012: never claim a measured win prob without a field).
    """


class UnknownObjectiveError(JointOptError):
    """A caller selected an objective name the registry does not know."""


class ScoringShareError(JointOptError):
    """Per-team player scoring-shares are missing, empty, or do not normalize to ~1 per team."""


class UniverseScoringError(JointOptError):
    """A candidate entry could not be scored on a universe (e.g. a pick references no realized match)."""


class MissingGroupTeamsError(JointOptError):
    """A group whose standings are scored is absent from ``group_teams`` (no silent team-list fallback).

    The standings scorer needs the group's full team set to build the predicted table; falling back to a
    realized order or an empty list would silently corrupt the standings term, so we refuse (CLAUDE.md:
    no silent failures). Supply ``group_teams`` covering every scored group.
    """


class OptimizerError(JointOptError):
    """The local search could not run (bad candidate lists, empty universe sample, ...)."""
