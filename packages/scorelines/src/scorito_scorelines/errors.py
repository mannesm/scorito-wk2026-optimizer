"""Typed exception hierarchy for WP3 scorelines. No silent failures (CLAUDE.md).

All subclass the WP0 ``ScoritoError`` so callers catching the shared base still work.
``ProvisionalRulesError`` is raised when a *used* scoring field is still ``provisional`` and the
optimizer is in strict mode (the per-package realization of risk R1 / ADR-0005).
"""

from __future__ import annotations

from scorito_contracts import RuleNotVerifiedError, ScoritoError

__all__ = [
    "ScorelinesError",
    "ProvisionalRulesError",
    "DegenerateGridError",
    "IncompleteFixtureError",
]


class ScorelinesError(ScoritoError):
    """Base for WP3 scoreline-optimizer failures."""


class ProvisionalRulesError(RuleNotVerifiedError, ScorelinesError):
    """A used scoring value is still ``provisional`` and the optimizer is strict.

    Subclasses the contract ``RuleNotVerifiedError`` (so the shared gate semantics carry through)
    *and* ``ScorelinesError`` (so package-level ``except ScorelinesError`` catches it). Carries the
    offending dotted rule paths on ``.provisional_paths``.
    """


class DegenerateGridError(ScorelinesError):
    """A ScoreGrid does not sum to ~1, is empty, ragged, or carries negative mass."""


class IncompleteFixtureError(ScorelinesError):
    """A group lacks its expected matches/teams, or a pick references an unknown match."""
