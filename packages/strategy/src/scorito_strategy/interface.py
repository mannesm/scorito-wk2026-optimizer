"""Public Protocols for WP6 — the swappable Objective and the SubmissionAdapter.

Downstream (WP8 orchestration) depends on these Protocols, not the concrete implementations.
The ``Objective`` is rule-agnostic (R1/R3): it scores a candidate entry to a scalar under the
active ``ScoringRules``. The ``SubmissionAdapter`` abstracts how an assembled ``Entry`` is emitted
for submission (D1 / ADR-0002: manual fill-sheet now, Playwright auto-submit later).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from scorito_contracts import Entry, ScoringRules


@dataclass(frozen=True)
class ObjectiveContext:
    """Everything an objective needs beyond the candidate picks themselves.

    ``rules`` is the active objective constants; ``standings_ev`` is the WP3-supplied expected
    points from the implied group tables (already summed across groups); ``field_sim`` is an
    optional opaque field-simulation result handed in by WP8 for the ``p_win`` / contrarian path.
    """

    rules: ScoringRules
    standings_ev: float = 0.0
    field_sim: object | None = None
    leverage: float = 0.0


@runtime_checkable
class Objective(Protocol):
    """Maps an assembled :class:`~scorito_contracts.Entry` to a scalar score.

    Implementations are PURE (no I/O) and DETERMINISTIC. ``score`` is what the selector maximizes.
    """

    name: str

    def score(self, entry: Entry, ctx: ObjectiveContext) -> float:
        """Scalar objective value for ``entry`` under ``ctx``."""
        ...

    def p_win_estimate(self, entry: Entry, ctx: ObjectiveContext) -> float | None:
        """The entry's estimated win probability, or ``None`` if this objective does not model it."""
        ...


@dataclass(frozen=True)
class SubmissionResult:
    """The outcome of handing an Entry to a SubmissionAdapter."""

    method: str  # "manual_fill_sheet" | "playwright" | ...
    submitted: bool  # True only when an automated adapter actually submitted
    artifact: str  # the fill-sheet text (manual) or a confirmation reference (auto)
    note: str = ""


@runtime_checkable
class SubmissionAdapter(Protocol):
    """Abstracts how an assembled Entry is emitted for submission (D1 / ADR-0002)."""

    name: str

    def submit(self, entry: Entry) -> SubmissionResult:
        """Emit/submit ``entry``; returns a :class:`SubmissionResult`."""
        ...
