"""Typed exception hierarchy for WP6 strategy. No silent failures (CLAUDE.md).

All subclass the WP0 ``ScoritoError`` so callers catching the shared base still work.
``ProvisionalRulesError`` is raised when a *used* scoring field is still ``provisional`` and the
assembler is in strict mode (the per-package realization of risk R1 / ADR-0005).
"""

from __future__ import annotations

from scorito_contracts import RuleNotVerifiedError, ScoritoError

__all__ = [
    "StrategyError",
    "ProvisionalRulesError",
    "EntryAssemblyError",
    "UnknownObjectiveError",
    "FillSheetError",
]


class StrategyError(ScoritoError):
    """Base for WP6 strategy / entry-assembly failures."""


class ProvisionalRulesError(RuleNotVerifiedError, StrategyError):
    """A used scoring value is still ``provisional`` and the assembler is strict.

    Subclasses the contract ``RuleNotVerifiedError`` (so the shared gate semantics carry through)
    *and* ``StrategyError`` (so package-level ``except StrategyError`` catches it). Carries the
    offending dotted rule paths on ``.provisional_paths``.
    """


class EntryAssemblyError(StrategyError):
    """The assembled entry violates a structural requirement.

    Examples: wrong scoreline count for the phase, wrong topscorer count vs ``rules``, a missing
    champion, a duplicated match_id, or a pick referencing a match not in the FixtureDraw.
    """


class UnknownObjectiveError(StrategyError):
    """A caller asked for an objective name not in the registry."""


class FillSheetError(StrategyError):
    """A fill-sheet could not be parsed back (round-trip / checksum failure)."""
