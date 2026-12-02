"""Topscorer selection: rank candidates by EV, apply the R8 floor + diversification, return picks.

``pick_topscorers`` is the MVP selection entry point (AC#1, #2). It is re-runnable per phase
(group, then each knockout round) and stateless across phases (AC#7) — pass a phase-appropriate
``e_goals_provider`` and it slices that phase's count from the verified rules.

The cross-package deliverable is ``scorito_contracts.TopscorerPick``; backend/confidence/EDGE
provenance live on the package-local ranking table (``rank_candidates`` / ``edge_report``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import structlog
from scorito_contracts import (
    OddsSnapshot,
    Phase,
    Player,
    ScoringRules,
    TopscorerPick,
)

from .config import TopscorersSettings, get_topscorers_settings
from .errors import NoCandidatesError, PositionUnverifiedError, ProvisionalRuleError
from .ev import build_estimate_row, edge_report
from .expected_goals import expected_phase_goals
from .interface import EGoalsProvider
from .types import EdgeReport, GoalEstimate, PlayerGoalEstimate, TeamXGContext

log = structlog.get_logger(__name__)


# --------------------------------------------------------------------------- provisional gate


def _rule_paths_used(phase: Phase, positions: set[str]) -> set[str]:
    """The scoring paths the selection depends on for this phase (count + per-goal per position)."""
    paths = {f"topscorers.{phase.value}.count"}
    for pos in positions:
        paths.add(f"topscorers.{phase.value}.per_goal.{pos}")
    return paths


def assert_rules_ok(
    phase: Phase,
    candidates: Sequence[Player],
    rules: ScoringRules,
    *,
    settings: TopscorersSettings,
) -> None:
    """Enforce the provisional gate on the scoring values AND the position sources we depend on.

    strict_provisional=True raises (ProvisionalRuleError for rules, PositionUnverifiedError for
    a provisional position source); False logs a loud warning and proceeds (AC#8). No silent pass.
    """
    positions = {p.position.value for p in candidates}
    used = _rule_paths_used(phase, positions)
    provisional = rules.provisional_fields(used)
    if provisional:
        if settings.strict_provisional:
            raise ProvisionalRuleError(provisional)
        log.warning("provisional_scoring_values", phase=phase.value, paths=provisional)

    unverified = [
        p.display for p in candidates if p.position_source.strip().lower() != "verified"
    ]
    if unverified:
        if settings.strict_provisional:
            raise PositionUnverifiedError(
                f"{len(unverified)} candidate(s) have a provisional position source (R8): "
                f"{', '.join(unverified[:8])}{'...' if len(unverified) > 8 else ''}. "
                "Verify positions in data/static/players.csv or run with strict_provisional=False."
            )
        log.warning("provisional_position_source", phase=phase.value, count=len(unverified))


# --------------------------------------------------------------------------- a concrete provider


class MarketEGoalsProvider:
    """Concrete ``EGoalsProvider``: de-vig anytime-scorer odds, fall back to a per-player prior.

    Construct it per phase with that phase's per-team match snapshots and E[matches] inputs. For
    GROUP pass ``group_match_count``; for KO pass ``advancement_weights`` (team iso3 -> P(plays)).
    ``priors`` is the explicit, low-confidence fallback E[goals/match] by player_id.

    ``team_xg_by_iso3`` (the opponent-difficulty fix) carries each team's own xG in its PRICED
    match(es) vs over the WHOLE phase (a ``TeamXGContext``, from the de-vigged grids). When supplied,
    a matched player's E[group] is the player's priced-match SHARE applied to the team's full-phase xG
    total — so an easy-opener team is no longer priced as "3x the easy opponent". When absent, the
    legacy ``avg(matched rate) * E[matches]`` aggregation is used (byte-for-byte unchanged).
    """

    def __init__(
        self,
        *,
        snapshots_by_team: Mapping[str, Sequence[OddsSnapshot]] | None = None,
        group_match_count: int | None = None,
        advancement_weights: Mapping[str, float] | None = None,
        priors: Mapping[str, float] | None = None,
        team_xg_by_iso3: Mapping[str, TeamXGContext] | None = None,
        settings: TopscorersSettings | None = None,
    ) -> None:
        self._snaps = snapshots_by_team or {}
        self._group_match_count = group_match_count
        self._advancement = advancement_weights
        self._priors = priors or {}
        self._team_xg = team_xg_by_iso3 or {}
        self._settings = settings or get_topscorers_settings()

    def _e_matches(self, player: Player) -> float:
        if self._group_match_count is not None:
            return float(self._group_match_count)
        if self._advancement is not None:
            return float(self._advancement.get(player.team.iso3, 0.0))
        # No fixture context supplied: a single match (caller likely passing per-match estimates).
        return 1.0

    def estimate(self, player: Player, phase: Phase) -> GoalEstimate:
        snaps = self._snaps.get(player.team.iso3)
        prior = self._priors.get(player.player_id)
        team_xg = self._team_xg.get(player.team.iso3)
        return expected_phase_goals(
            player,
            snaps,
            e_matches=self._e_matches(player),
            fallback_prior=prior,
            settings=self._settings,
            team_xg=team_xg,
        )


# --------------------------------------------------------------------------- ranking + selection


def rank_candidates(
    phase: Phase,
    candidates: Sequence[Player],
    rules: ScoringRules,
    *,
    e_goals_provider: EGoalsProvider,
    settings: TopscorersSettings | None = None,
) -> list[PlayerGoalEstimate]:
    """Compute the full EV ranking table for ALL candidates (so flipping `count` re-slices free)."""
    settings = settings or get_topscorers_settings()
    rows: list[PlayerGoalEstimate] = []
    for player in candidates:
        estimate = e_goals_provider.estimate(player, phase)
        rows.append(build_estimate_row(player, estimate, phase, rules, settings=settings))
    rows.sort(key=lambda r: r.expected_points, reverse=True)
    _log_spot_check(phase, rows)
    return rows


def _log_spot_check(phase: Phase, rows: Sequence[PlayerGoalEstimate], top_n: int = 30) -> None:
    """Log the top-N ranking rows for human sanity-checking (R8 watch-list).

    Surfaces (player, position, E[goals], EV, source, selectable) so a degenerate high-multiplier
    pick (e.g. a GK/DEF topping the slate off a noisy/mis-joined line) is caught by eye.
    """
    table = [
        {
            "player": r.player.display,
            "team": r.player.team.iso3,
            "pos": r.player.position.value,
            "e_goals": round(r.expected_goals, 3),
            "ev": round(r.expected_points, 2),
            "source": r.backend,
            "selectable": r.selectable,
            "floor": r.floor_used,
            "excluded": r.excluded,
            "edge": r.is_edge,
        }
        for r in rows[:top_n]
    ]
    log.info("topscorer_spot_check", phase=phase.value, top_n=min(top_n, len(rows)), ranking=table)


def _select_with_diversification(
    rows: Sequence[PlayerGoalEstimate], count: int, *, settings: TopscorersSettings
) -> list[PlayerGoalEstimate]:
    """Greedy EV selection of `count` rows, capping picks per team if diversification is on.

    Rows must already be EV-sorted desc and pre-filtered to those clearing the R8 floor.
    """
    selected: list[PlayerGoalEstimate] = []
    per_team: dict[str, int] = {}
    cap = settings.max_candidates_per_team
    for row in rows:
        if len(selected) >= count:
            break
        iso3 = row.player.team.iso3
        if settings.enforce_team_diversification and per_team.get(iso3, 0) >= cap:
            continue
        selected.append(row)
        per_team[iso3] = per_team.get(iso3, 0) + 1
    # If diversification starved us (e.g. few teams), backfill ignoring the cap to honor `count`.
    if len(selected) < count:
        chosen_ids = {r.player.player_id for r in selected}
        for row in rows:
            if len(selected) >= count:
                break
            if row.player.player_id not in chosen_ids:
                selected.append(row)
    return selected[:count]


def pick_topscorers(
    phase: Phase,
    candidates: Sequence[Player],
    rules: ScoringRules,
    *,
    e_goals_provider: EGoalsProvider,
    settings: TopscorersSettings | None = None,
) -> list[TopscorerPick]:
    """Select ``rules.topscorer_count(phase)`` topscorers, EV-ranked desc (AC#1, #2).

    Pipeline: provisional gate -> EV ranking -> drop sub-floor candidates (R8) -> diversified
    greedy selection -> emit TopscorerPick (phase, player, expected_goals, expected_points).
    """
    settings = settings or get_topscorers_settings()
    if not candidates:
        raise NoCandidatesError(f"No candidates supplied for phase {phase.value}.")

    assert_rules_ok(phase, candidates, rules, settings=settings)

    count = rules.topscorer_count(phase)
    rows = rank_candidates(
        phase, candidates, rules, e_goals_provider=e_goals_provider, settings=settings
    )

    out_list = set(settings.exclude_player_ids)
    if out_list:
        dropped_out = [r for r in rows if r.player.player_id in out_list]
        if dropped_out:
            log.info(
                "topscorer_out_list_excluded",
                phase=phase.value,
                reason="injury/suspension out-list (KO has no replacement)",
                excluded=[(r.player.display, r.player.team.iso3) for r in dropped_out][:12],
            )
    eligible = [r for r in rows if r.selectable and r.player.player_id not in out_list]
    excluded = [r for r in rows if r.excluded]
    floored = [r for r in rows if not r.excluded and not r.clears_floor]
    if excluded:
        log.info(
            "r8_position_excluded",
            phase=phase.value,
            exclude_positions=list(settings.exclude_positions),
            excluded=[(r.player.display, r.player.position.value) for r in excluded][:12],
        )
    if floored:
        log.info(
            "r8_floor_dropped",
            phase=phase.value,
            floors=settings.min_expected_goals_by_position,
            dropped=[
                (r.player.display, r.player.position.value, round(r.expected_goals, 3), r.floor_used)
                for r in floored
            ][:12],
        )
    if not eligible:
        raise NoCandidatesError(
            f"No candidate is selectable for phase {phase.value} (R8 guard): all candidates were "
            f"position-excluded ({list(settings.exclude_positions)}) or below their position-aware "
            f"E[goals] floor ({settings.min_expected_goals_by_position}). "
            "Lower the floors / adjust exclude_positions or check the estimates."
        )

    selected = _select_with_diversification(eligible, count, settings=settings)
    if len(selected) < count:
        log.warning(
            "underfilled_slate",
            phase=phase.value,
            requested=count,
            produced=len(selected),
            reason="too few candidates cleared the floor",
        )

    picks = [
        TopscorerPick(
            phase=phase,
            player=row.player,
            expected_goals=row.expected_goals,
            expected_points=row.expected_points,
        )
        for row in selected
    ]
    log.info(
        "topscorers_selected",
        phase=phase.value,
        count=len(picks),
        picks=[(p.player.display, round(p.expected_points, 2)) for p in picks],
    )
    return picks


def contrarian_value_report(
    phase: Phase,
    candidates: Sequence[Player],
    rules: ScoringRules,
    *,
    e_goals_provider: EGoalsProvider,
    settings: TopscorersSettings | None = None,
) -> EdgeReport:
    """Surface THE EDGE: under-priced DEF/GK/MID penalty/set-piece takers (a diagnostic, not a pick)."""
    settings = settings or get_topscorers_settings()
    rows = rank_candidates(
        phase, candidates, rules, e_goals_provider=e_goals_provider, settings=settings
    )
    return edge_report(rows, phase)


# --------------------------------------------------------------------------- concrete selector


class TopscorerService:
    """Concrete ``TopscorerSelector``: a clean object for WP6 to call (wraps the functions).

    Holds the ``TopscorersSettings`` so callers configure once and reuse across phases. The
    selection is still stateless across phases (AC#7); the service just bundles the settings and the
    module-level pipeline (``pick_topscorers`` / ``rank_candidates`` / ``contrarian_value_report``).
    """

    def __init__(self, settings: TopscorersSettings | None = None) -> None:
        self._settings = settings or get_topscorers_settings()

    @property
    def settings(self) -> TopscorersSettings:
        return self._settings

    def pick_topscorers(
        self,
        phase: Phase,
        candidates: Sequence[Player],
        rules: ScoringRules,
        *,
        e_goals_provider: EGoalsProvider,
    ) -> list[TopscorerPick]:
        return pick_topscorers(
            phase, candidates, rules,
            e_goals_provider=e_goals_provider, settings=self._settings,
        )

    def rank_candidates(
        self,
        phase: Phase,
        candidates: Sequence[Player],
        rules: ScoringRules,
        *,
        e_goals_provider: EGoalsProvider,
    ) -> list[PlayerGoalEstimate]:
        return rank_candidates(
            phase, candidates, rules,
            e_goals_provider=e_goals_provider, settings=self._settings,
        )

    def contrarian_value_report(
        self,
        phase: Phase,
        candidates: Sequence[Player],
        rules: ScoringRules,
        *,
        e_goals_provider: EGoalsProvider,
    ) -> EdgeReport:
        return contrarian_value_report(
            phase, candidates, rules,
            e_goals_provider=e_goals_provider, settings=self._settings,
        )
