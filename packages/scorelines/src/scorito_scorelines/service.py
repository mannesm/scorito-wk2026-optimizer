"""ScorelineService — the concrete WP3 optimizer.

- ``pick_match`` / ``pick_scorelines``: stage-1 independent per-match EV argmax (mode-free).
- ``pick_group_stage``: stage-2 standings-coupled picks via per-group coordinate-ascent local search.
- ``ev_surface``: the per-cell EV map for WP6's contrarian re-ranking.

Calls the provisional-rules gate (``rules.assert_verified``) once up front with exactly the fields the
EV kernel reads (R1 / ADR-0005). In strict mode a provisional used field raises
``ProvisionalRulesError``; otherwise it logs a loud warning and proceeds.
"""

from __future__ import annotations

import structlog
from scorito_contracts import (
    FixtureDraw,
    GroupStandingProbs,
    Match,
    Phase,
    RuleNotVerifiedError,
    ScoreGrid,
    ScorelinePick,
    ScoringRules,
)

from .config import ScorelinesSettings, get_scorelines_settings
from .errors import IncompleteFixtureError, ProvisionalRulesError
from .ev import argmax_scoreline, expected_points, used_rule_paths
from .standings_coupling import couple_group

log = structlog.get_logger(__name__)


class ScorelineService:
    """Concrete :class:`~scorito_scorelines.interface.ScorelineOptimizer`."""

    def __init__(self, settings: ScorelinesSettings | None = None) -> None:
        self.settings = settings or get_scorelines_settings()

    # ---- the provisional-rules gate -----------------------------------------

    def _gate(self, phase: Phase, rules: ScoringRules) -> None:
        used = used_rule_paths(phase, rules)
        try:
            provisional = rules.assert_verified(used=used, strict=self.settings.strict_rules)
        except RuleNotVerifiedError as e:
            # Re-raise as the package-typed error (keeps the offending paths on .provisional_paths).
            raise ProvisionalRulesError(e.provisional_paths) from e
        if provisional:
            log.warning(
                "scorelines.provisional_rules",
                provisional_paths=provisional,
                strict=self.settings.strict_rules,
                action="proceeding (non-strict)",
            )

    # ---- EV surface (WP6 hook) ----------------------------------------------

    def ev_surface(
        self, grid: ScoreGrid, phase: Phase, rules: ScoringRules
    ) -> dict[tuple[int, int], float]:
        return expected_points(grid, phase, rules, settings=self.settings)

    # ---- stage 1: independent per-match argmax ------------------------------

    def pick_match(
        self, grid: ScoreGrid, phase: Phase = Phase.GROUP, rules: ScoringRules | None = None
    ) -> ScorelinePick:
        if rules is None:
            raise IncompleteFixtureError("pick_match requires a ScoringRules instance.")
        self._gate(phase, rules)
        return self._pick_match_no_gate(grid, phase, rules)

    def _pick_match_no_gate(
        self, grid: ScoreGrid, phase: Phase, rules: ScoringRules
    ) -> ScorelinePick:
        h, a, ev, alternatives = argmax_scoreline(grid, phase, rules, settings=self.settings)
        return ScorelinePick(
            match_id=grid.match_id,
            home_goals=h,
            away_goals=a,
            expected_points=ev,
            grid_source=grid.source,
            top_alternatives=alternatives,
        )

    def pick_scorelines(
        self,
        grids: list[ScoreGrid],
        fixtures: FixtureDraw | None = None,
        rules: ScoringRules | None = None,
        phase: Phase = Phase.GROUP,
    ) -> list[ScorelinePick]:
        """Stage-1 picks for all supplied grids (independent per-match argmax).

        ``fixtures`` is accepted for interface symmetry / future validation but stage-1 needs only the
        grids. Each pick echoes its grid's ``source`` for the audit trail.
        """
        if rules is None:
            raise IncompleteFixtureError("pick_scorelines requires a ScoringRules instance.")
        self._gate(phase, rules)
        if not grids:
            raise IncompleteFixtureError("pick_scorelines received no grids.")
        return [self._pick_match_no_gate(g, phase, rules) for g in grids]

    # ---- stage 2: standings-coupled picks -----------------------------------

    def pick_group_stage(
        self,
        grids: list[ScoreGrid],
        fixtures: FixtureDraw,
        rules: ScoringRules,
        standings: dict[str, GroupStandingProbs],
        phase: Phase = Phase.GROUP,
    ) -> list[ScorelinePick]:
        """Coupling-aware picks. Optimizes each group independently; falls back to stage-1 picks for
        any match whose group lacks a ``GroupStandingProbs`` (or when ``coupling_mode == "off"``)."""
        self._gate(phase, rules)
        if not grids:
            raise IncompleteFixtureError("pick_group_stage received no grids.")

        grid_by_id: dict[str, ScoreGrid] = {}
        for g in grids:
            if g.match_id in grid_by_id:
                raise IncompleteFixtureError(f"Duplicate grid for match_id {g.match_id!r}.")
            grid_by_id[g.match_id] = g

        match_by_id: dict[str, Match] = {m.match_id: m for m in fixtures.matches}
        # Stage-1 baseline for every grid (also our fallback).
        baseline: dict[str, ScorelinePick] = {
            g.match_id: self._pick_match_no_gate(g, phase, rules) for g in grids
        }

        if self.settings.coupling_mode == "off":
            return [baseline[g.match_id] for g in grids]

        # Group the supplied grids by their match's group.
        groups: dict[str, list[str]] = {}
        for g in grids:
            m = match_by_id.get(g.match_id)
            if m is None:
                raise IncompleteFixtureError(
                    f"Grid {g.match_id!r} has no matching Match in the FixtureDraw."
                )
            if m.group is None:
                raise IncompleteFixtureError(f"Match {g.match_id!r} has no group (phase {m.phase}).")
            groups.setdefault(m.group, []).append(g.match_id)

        coupled: dict[str, tuple[int, int]] = {}
        for group_name, match_ids in groups.items():
            sp = standings.get(group_name)
            teams = fixtures.groups.get(group_name)
            if sp is None or teams is None:
                # No standings info (or unknown group) -> keep stage-1 picks for this group.
                log.warning(
                    "scorelines.coupling_skip_group",
                    group=group_name,
                    reason="missing GroupStandingProbs or group teams",
                )
                continue
            ordered_ids = sorted(match_ids)  # determinism
            sub_grids = [grid_by_id[mid] for mid in ordered_ids]
            orientations = [
                (match_by_id[mid].home.iso3, match_by_id[mid].away.iso3) for mid in ordered_ids
            ]
            start_picks = [
                (baseline[mid].home_goals, baseline[mid].away_goals) for mid in ordered_ids
            ]
            team_iso = [t.iso3 for t in teams]
            new_picks, coupled_ev, naive_ev = couple_group(
                picks=start_picks,
                grids=sub_grids,
                orientations=orientations,
                teams=team_iso,
                phase=phase,
                rules=rules,
                standing_probs=sp,
                settings=self.settings,
            )
            log.info(
                "scorelines.group_coupled",
                group=group_name,
                naive_total_ev=naive_ev,
                coupled_total_ev=coupled_ev,
            )
            for mid, pick in zip(ordered_ids, new_picks, strict=True):
                coupled[mid] = pick

        # Assemble final picks in the input grid order; recompute EV + alternatives for swapped picks.
        out: list[ScorelinePick] = []
        for g in grids:
            if g.match_id in coupled and coupled[g.match_id] != (
                baseline[g.match_id].home_goals,
                baseline[g.match_id].away_goals,
            ):
                out.append(self._pick_for_chosen(g, coupled[g.match_id], phase, rules))
            else:
                out.append(baseline[g.match_id])
        return out

    def _pick_for_chosen(
        self,
        grid: ScoreGrid,
        chosen: tuple[int, int],
        phase: Phase,
        rules: ScoringRules,
    ) -> ScorelinePick:
        """Build a ScorelinePick for an explicitly-chosen (coupled) scoreline.

        ``expected_points`` is the chosen pick's own match EV (NOT the argmax); ``top_alternatives``
        are the match's other top EV scorelines for the audit panel.
        """
        from .ev import expected_points_for_pick, rank_surface

        surface = self.ev_surface(grid, phase, rules)
        ranked = rank_surface(surface)
        ev = expected_points_for_pick(chosen, grid, phase, rules)
        alts = tuple(
            (h, a, e) for (h, a, e) in ranked if (h, a) != chosen
        )[: self.settings.top_alternatives_k]
        return ScorelinePick(
            match_id=grid.match_id,
            home_goals=chosen[0],
            away_goals=chosen[1],
            expected_points=ev,
            grid_source=grid.source,
            top_alternatives=alts,
        )
