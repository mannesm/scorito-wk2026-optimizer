"""Typed exception hierarchy for the topscorer selector. No silent failures (CLAUDE.md).

All subclass the WP0 ``ScoritoError`` via ``ModelError`` so callers catching the shared error
still work. ``ProvisionalRuleError`` re-uses the contracts ``RuleNotVerifiedError`` semantics for
the strict provisional gate.
"""

from __future__ import annotations

from scorito_contracts import ModelError, RuleNotVerifiedError

__all__ = [
    "TopscorerError",
    "MissingScorerOddsError",
    "PositionUnverifiedError",
    "ProvisionalRuleError",
    "NoCandidatesError",
    "GoalEstimateError",
]


class TopscorerError(ModelError):
    """Base for topscorer-selection failures (subclass of the WP0 ModelError/ScoritoError)."""


class MissingScorerOddsError(TopscorerError):
    """A market estimate was demanded but no anytime-scorer quote was available."""


class PositionUnverifiedError(TopscorerError):
    """A candidate's ``position_source`` is provisional while ``strict_provisional`` is on (R8)."""


class NoCandidatesError(TopscorerError):
    """No candidates survived estimation/filtering, so a slate cannot be produced."""


class GoalEstimateError(TopscorerError):
    """A goal-rate estimate could not be produced from either backend for a candidate."""


class ProvisionalRuleError(RuleNotVerifiedError):
    """A scoring value the selector depends on is provisional while strict mode is on.

    Subclass of the contracts ``RuleNotVerifiedError`` so the shared provisional gate catch works.
    """
