"""objective.py — the swappable Objective selector (R3, ADR-0009).

Three objectives, all rule-agnostic and deterministic:

  - ``ev_points`` (MVP core): score = the entry's ``expected_total_points`` (passthrough — the picks
    are already EV-optimal under ``ScoringRules``). No field model, no sim.
  - ``expected_rank`` (DEFAULT, ADR-0009): in a 1M+ tiered-prize national pool, to FIRST ORDER
    maximizing E[points] maximizes expected rank, so MVP ``expected_rank`` == ``ev_points`` assembly.
    A hook (``leverage`` + an optional opaque field/ownership model on the context) is provided for a
    MILD contrarian tilt. AGGRESSIVE contrarianism is the upside layer and needs a field sim — Scorito
    publishes NO ownership data, so only QUALITATIVE crowd signals are available (the field over-picks
    the favorite champion / draws / inflated 3-0 scores). Until a field sim is wired, this objective
    degrades to ``ev_points`` and logs that the leverage hook is inert.
  - ``p_win`` (UPSIDE, documented stub): defers entirely to a provided field-simulation result
    (``ctx.field_sim`` carrying a ``p_win`` attribute). Without one it returns ``None`` for the
    estimate and falls back to the EV score, logging the downgrade. Never claims a measured win prob
    (R6: 1 tournament = 1 sample; the field-sim P(win) is directional only).

Selection is by name via :func:`get_objective` (registry); an unknown name raises
``UnknownObjectiveError``.
"""

from __future__ import annotations

import structlog
from scorito_contracts import Entry

from .errors import UnknownObjectiveError
from .interface import Objective, ObjectiveContext

log = structlog.get_logger(__name__)

_SENTINEL = object()


def _field_sim_p_win(field_sim: object | None) -> float | None:
    """Read a ``p_win`` off an opaque field-sim result, if it carries one."""
    if field_sim is None:
        return None
    value = getattr(field_sim, "p_win", _SENTINEL)
    if value is _SENTINEL:
        return None
    return float(value)  # type: ignore[arg-type]


def _ev_score(entry: Entry, ctx: ObjectiveContext) -> float:
    """The additive expected-points score: the entry's precomputed total.

    ``standings_ev`` on the context is already folded into ``entry.expected_total_points`` by the
    assembler, so we read the entry total directly (single source of truth, no double counting).
    """
    return float(entry.expected_total_points)


class EvPointsObjective:
    """MVP core: additive expected points under ``ScoringRules`` (passthrough)."""

    name = "ev_points"

    def score(self, entry: Entry, ctx: ObjectiveContext) -> float:
        return _ev_score(entry, ctx)

    def p_win_estimate(self, entry: Entry, ctx: ObjectiveContext) -> float | None:
        return None  # EV objective does not model the pool


class ExpectedRankObjective:
    """DEFAULT (ADR-0009): to first order == ev_points; hook for a mild contrarian tilt.

    The ``leverage`` knob + an opaque field/ownership model on ``ctx.field_sim`` are the upside hook.
    Until a field sim is supplied the tilt is inert and we score by EV (logged once per call when a
    non-zero leverage was requested without a field model, so over-tilting can't pass silently).
    """

    name = "expected_rank"

    def score(self, entry: Entry, ctx: ObjectiveContext) -> float:
        if ctx.leverage and ctx.field_sim is None:
            log.warning(
                "strategy.expected_rank_leverage_inert",
                leverage=ctx.leverage,
                reason="no field_sim supplied; contrarian tilt needs a field model (upside layer)",
            )
        # MVP: first-order, maximizing E[points] maximizes expected rank in the large pool.
        return _ev_score(entry, ctx)

    def p_win_estimate(self, entry: Entry, ctx: ObjectiveContext) -> float | None:
        return _field_sim_p_win(ctx.field_sim)


class PWinObjective:
    """UPSIDE stub: defers to a provided field-simulation result.

    ``ctx.field_sim`` is expected to carry a ``p_win`` (and optionally ``expected_rank``) attribute,
    produced by the WP6 field sim consuming WP5 CRN tournament samples. Without one this is a
    documented no-op that falls back to the EV score and reports no win probability (R6: never
    claim a measured P(win) from a single-tournament backtest).
    """

    name = "p_win"

    def score(self, entry: Entry, ctx: ObjectiveContext) -> float:
        p_win = _field_sim_p_win(ctx.field_sim)
        if p_win is not None:
            return p_win
        log.warning(
            "strategy.p_win_no_field_sim",
            action="falling back to EV score; p_win is a documented stub without a field sim",
        )
        return _ev_score(entry, ctx)

    def p_win_estimate(self, entry: Entry, ctx: ObjectiveContext) -> float | None:
        return _field_sim_p_win(ctx.field_sim)


_REGISTRY: dict[str, Objective] = {
    EvPointsObjective.name: EvPointsObjective(),
    ExpectedRankObjective.name: ExpectedRankObjective(),
    PWinObjective.name: PWinObjective(),
}


def get_objective(name: str) -> Objective:
    """Registry lookup; raises ``UnknownObjectiveError`` for an unknown name."""
    obj = _REGISTRY.get(name)
    if obj is None:
        raise UnknownObjectiveError(f"Unknown objective {name!r}. Known: {sorted(_REGISTRY)}.")
    return obj


def available_objectives() -> tuple[str, ...]:
    """The registered objective names (sorted, deterministic)."""
    return tuple(sorted(_REGISTRY))
