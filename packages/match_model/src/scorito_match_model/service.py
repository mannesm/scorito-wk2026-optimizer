"""MatchModelService — routes market-primary / history-fallback and computes group standings.

Implements the ``MatchProbabilityProvider`` Protocol. ``grid`` returns a MARKET grid when a usable
1X2 + O/U book is present, else falls back to the (optional) ``HistoryModel`` (HISTORY grid). If the
market is unusable and no history model is supplied, the underlying typed error propagates (no
silent failure / no degenerate grid).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import structlog
from scorito_contracts import (
    FixtureDraw,
    GroupStandingProbs,
    Match,
    OddsSnapshot,
    ScoreGrid,
    TeamRef,
)

from .config import MatchModelSettings, get_match_model_settings
from .devig import devig, devig_books_used
from .errors import DevigError, StandingsError
from .history import HistoryModel
from .invert import grid_from_devig
from .standings import _pair_key, group_standings

log = structlog.get_logger(__name__)


class MatchModelService:
    """Default ``MatchProbabilityProvider`` with market-primary / history-fallback routing."""

    def __init__(
        self,
        settings: MatchModelSettings | None = None,
        history: HistoryModel | None = None,
    ) -> None:
        self._settings = settings or get_match_model_settings()
        self._history = history

    @property
    def settings(self) -> MatchModelSettings:
        return self._settings

    def grid(self, match: Match, odds: OddsSnapshot | None) -> ScoreGrid:
        """MARKET grid if odds present & complete; else HISTORY (or raises if neither works)."""
        if odds is not None:
            try:
                dv = devig(
                    odds,
                    method=self._settings.devig_method,
                    settings=self._settings,
                    home_team=match.home.display,
                    away_team=match.away.display,
                )
                provenance = (
                    f"region:{odds.region}",
                    *devig_books_used(odds, settings=self._settings),
                )
                return grid_from_devig(
                    match.match_id, dv, settings=self._settings, provenance=provenance
                )
            except DevigError as e:
                # unusable/degenerate book -> route to history (or re-raise if no fallback)
                if self._history is None:
                    raise
                log.info(
                    "market_unusable_route_to_history",
                    match_id=match.match_id,
                    reason=str(e),
                )
        if self._history is None:
            raise DevigError(
                f"No usable market for {match.match_id} and no HistoryModel configured "
                "(refusing to emit a degenerate grid)."
            )
        return self._history.grid(match, max_goals=self._settings.max_goals)

    def standings(
        self,
        group: str,
        draw: FixtureDraw,
        grids: Mapping[str, ScoreGrid],
        *,
        tiebreakers: Sequence[str] | None = None,
        fifa_rank: Mapping[str, int] | None = None,
    ) -> GroupStandingProbs:
        """Compute group standings from the 6 group-match grids (keyed by match_id).

        ``grids`` maps match_id -> ScoreGrid. We resolve each match's (home, away) iso3 from the
        FixtureDraw so the grid orientation is correct, then key by the unordered team pair for the
        standings enumeration. The grid's matrix orientation (home=match.home) is preserved by
        keying the pair as (home_iso3, away_iso3) only when sorted; standings re-derives orientation
        from the canonical pair, so we pass an orientation-aware grid.
        """
        teams = list(draw.groups.get(group, ()))
        if len(teams) != 4:
            raise StandingsError(f"Group {group} not found / not 4 teams in draw.")
        group_team_ids = {t.iso3 for t in teams}

        # match_id -> Match, restricted to this group's matches
        group_matches = [
            m
            for m in draw.matches
            if m.group == group and m.home.iso3 in group_team_ids and m.away.iso3 in group_team_ids
        ]

        pair_grids: dict[tuple[str, str], ScoreGrid] = {}
        for m in group_matches:
            if m.match_id not in grids:
                continue
            g = grids[m.match_id]
            key = _pair_key(m.home.iso3, m.away.iso3)
            # canonical pair orientation is (key[0]=home, key[1]=away); flip the matrix if needed
            if key == (m.home.iso3, m.away.iso3):
                pair_grids[key] = g
            else:
                pair_grids[key] = _transpose_grid(g)

        return group_standings(
            group,
            teams,
            pair_grids,
            tiebreakers if tiebreakers is not None else _default_tiebreakers(),
            fifa_rank=fifa_rank,
            settings=self._settings,
        )


def _default_tiebreakers() -> tuple[str, ...]:
    """The verified WC2026 tiebreaker order (config/scoring_rules.yaml standings.tiebreakers)."""
    return (
        "h2h_points",
        "h2h_goal_difference",
        "h2h_goals_scored",
        "reapply_h2h_among_still_tied",
        "overall_goal_difference",
        "overall_goals_scored",
        "fifa_ranking",
    )


def _transpose_grid(grid: ScoreGrid) -> ScoreGrid:
    """Return a grid with home/away swapped (matrix[a][h]) so canonical pair orientation holds."""
    n = len(grid.matrix)
    transposed = tuple(
        tuple(grid.matrix[h][a] for h in range(n)) for a in range(len(grid.matrix[0]))
    )
    return grid.model_copy(
        update={
            "matrix": transposed,
            "lambda_home": grid.lambda_away,
            "lambda_away": grid.lambda_home,
        }
    )


def standings_from_team_grids(
    group: str,
    teams: Sequence[TeamRef],
    pair_grids: Mapping[tuple[str, str], ScoreGrid],
    *,
    tiebreakers: Sequence[str] | None = None,
    fifa_rank: Mapping[str, int] | None = None,
    settings: MatchModelSettings | None = None,
) -> GroupStandingProbs:
    """Convenience entry: standings directly from canonical-pair-keyed grids (home=pair[0])."""
    return group_standings(
        group,
        list(teams),
        pair_grids,
        tiebreakers if tiebreakers is not None else _default_tiebreakers(),
        fifa_rank=fifa_rank,
        settings=settings or get_match_model_settings(),
    )
