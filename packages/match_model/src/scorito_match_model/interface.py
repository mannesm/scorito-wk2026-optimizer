"""The public Protocol: a backend that turns a (Match, OddsSnapshot|None) into a ScoreGrid.

Downstream packages (WP3/4/5) depend on this Protocol, not on the concrete service — the
market-primary / history-fallback routing is hidden behind ``grid``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from scorito_contracts import Match, OddsSnapshot, ScoreGrid


@runtime_checkable
class MatchProbabilityProvider(Protocol):
    """Returns the universal per-match ScoreGrid.

    MARKET source when complete odds are present; HISTORY source otherwise (or raises a typed
    error if neither path can produce a grid — no silent failures).
    """

    def grid(self, match: Match, odds: OddsSnapshot | None) -> ScoreGrid: ...
