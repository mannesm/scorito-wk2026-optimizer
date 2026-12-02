"""JointOptService — the high-level WP9 entry point.

Wires the four layers (universe scorer + field + functional + local search) into one offline, deterministic
call: derive the fixture geometry from the ``FixtureDraw`` + grids, run the provisional-rules gate, sample
the field, precompute CRN player goals, score the field on the SAME universes, build per-match top-k EV
candidate lists, and run :class:`~scorito_jointopt.optimize.JointOptimizer`. Returns ``(optimized
EntryCandidate, FieldSimReport)`` — the report is the opaque ``field_sim`` object the existing
``StrategyService.build_entry(..., field_sim=report)`` routes to ``ObjectiveContext.field_sim`` unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import structlog
from scorito_contracts import (
    FixtureDraw,
    Phase,
    RuleNotVerifiedError,
    ScoreGrid,
    ScoringRules,
)
from scorito_scorelines import expected_points, rank_surface
from scorito_tournament import RichUniverse

from .config import JointOptSettings, get_jointopt_settings
from .errors import OptimizerError, ProvisionalRulesError
from .field import FieldModel
from .optimize import JointOptimizer
from .types import EntryCandidate, FieldSimReport, PrizeTable
from .universe_scorer import precompute_player_goals, score_entry_over_sample

log = structlog.get_logger(__name__)

# The dotted scoring paths the GROUP universe scorer depends on (R1 gate input). Mirrors the strategy
# assembler's GROUP_USED_RULE_PATHS — the universe scorer reads the same constants.
_GROUP_USED_RULE_PATHS: frozenset[str] = frozenset(
    {
        "match.GROUP.exact",
        "match.GROUP.toto",
        "stacking.exact_and_toto_stack",
        "standings.per_position",
        "topscorers.GROUP.count",
        "topscorers.GROUP.per_goal.GK",
        "topscorers.GROUP.per_goal.DEF",
        "topscorers.GROUP.per_goal.MID",
        "topscorers.GROUP.per_goal.ATT",
        "scoring_goals_only",
        "champion_bonus",
    }
)


def used_rule_paths(phase: Phase) -> frozenset[str]:
    """The dotted scoring paths the universe scorer depends on for ``phase`` (R1 gate input)."""
    if phase is Phase.GROUP:
        return _GROUP_USED_RULE_PATHS
    pfx = phase.value
    return frozenset(
        {
            f"match.{pfx}.exact",
            f"match.{pfx}.toto",
            "stacking.exact_and_toto_stack",
            f"topscorers.{pfx}.count",
            f"topscorers.{pfx}.per_goal.GK",
            f"topscorers.{pfx}.per_goal.DEF",
            f"topscorers.{pfx}.per_goal.MID",
            f"topscorers.{pfx}.per_goal.ATT",
            "scoring_goals_only",
            "champion_bonus",
        }
    )


def assert_rules_ok(phase: Phase, rules: ScoringRules, *, strict: bool) -> None:
    """Run the provisional-rules gate over the fields the universe scorer uses (no silent failure)."""
    used = set(used_rule_paths(phase))
    try:
        provisional = rules.assert_verified(used=used, strict=strict)
    except RuleNotVerifiedError as e:
        raise ProvisionalRulesError(e.provisional_paths) from e
    if provisional:
        log.warning("jointopt.provisional_rules", provisional_paths=provisional, strict=strict)


def fixture_geometry(
    draw: FixtureDraw, phase: Phase
) -> tuple[dict[str, tuple[str, str]], dict[str, str], dict[str, tuple[str, ...]]]:
    """Derive ``(orientation, group_of_match, group_teams)`` from a FixtureDraw for ``phase``.

    * ``orientation[match_id] = (home_iso3, away_iso3)`` (the grid/fixture orientation).
    * ``group_of_match[match_id] = group_letter``.
    * ``group_teams[group] = (iso3, ...)`` (the 4 group teams).
    """
    orientation: dict[str, tuple[str, str]] = {}
    group_of_match: dict[str, str] = {}
    for m in draw.matches:
        if m.phase is not phase:
            continue
        orientation[m.match_id] = (m.home.iso3, m.away.iso3)
        if m.group is not None:
            group_of_match[m.match_id] = m.group
    group_teams = {g: tuple(t.iso3 for t in teams) for g, teams in draw.groups.items()}
    return orientation, group_of_match, group_teams


def candidates_by_match(
    draw: FixtureDraw,
    grids: Sequence[ScoreGrid],
    phase: Phase,
    rules: ScoringRules,
    *,
    k: int,
) -> dict[str, list[tuple[int, int]]]:
    """Per-match top-k EV scoreline candidates (via ``scorelines.rank_surface``) for the local search.

    Reuses the WP3 EV surface so the contrarian search explores the same defensible candidate set the EV
    optimizer ranks (it only deviates onto a near-EV alternative when the field/tail justify it).
    """
    grid_by_id = {g.match_id: g for g in grids}
    out: dict[str, list[tuple[int, int]]] = {}
    for m in draw.matches:
        if m.phase is not phase:
            continue
        g = grid_by_id.get(m.match_id)
        if g is None:
            raise OptimizerError(f"candidates_by_match: no grid for match {m.match_id!r}.")
        surface = expected_points(g, phase, rules)
        ranked = rank_surface(surface)
        out[m.match_id] = [(h, a) for (h, a, _ev) in ranked[:k]]
    return out


def score_field(
    opponents: Sequence[EntryCandidate],
    universes: Sequence[RichUniverse],
    rules: ScoringRules,
    *,
    fixture_orientation: Mapping[str, tuple[str, str]],
    group_of_match: Mapping[str, str],
    group_teams: Mapping[str, tuple[str, ...]],
    team_shares: Mapping[str, Mapping[str, float]],
    player_goals_cache: Sequence[Mapping[str, int]],
    seed: int,
    crn: bool = True,
    tiebreakers: Sequence[str] | None = None,
    fifa_rank: Mapping[str, int] | None = None,
) -> np.ndarray:
    """Score every opponent on the SAME universes -> the field matrix ``F ∈ ℝ^{n_opp × N}`` (CRN-paired)."""
    if not opponents:
        return np.empty((0, len(universes)), dtype=float)
    rows = [
        score_entry_over_sample(
            opp,
            universes,
            rules,
            fixture_orientation=fixture_orientation,
            group_of_match=group_of_match,
            group_teams=group_teams,
            team_shares=team_shares,
            seed=seed,
            crn=crn,
            tiebreakers=tiebreakers,
            fifa_rank=fifa_rank,
            player_goals_cache=player_goals_cache,
        )
        for opp in opponents
    ]
    return np.vstack(rows)


class JointOptService:
    """The single high-level WP9 service (offline, deterministic given the universe sample + priors)."""

    def __init__(self, settings: JointOptSettings | None = None) -> None:
        self.settings = settings or get_jointopt_settings()
        self.optimizer = JointOptimizer(self.settings)

    def run(
        self,
        entry0: EntryCandidate,
        *,
        universes: Sequence[RichUniverse],
        rules: ScoringRules,
        draw: FixtureDraw,
        grids: Sequence[ScoreGrid],
        team_shares: Mapping[str, Mapping[str, float]],
        field_model: FieldModel | None = None,
        champion_probs: Mapping[str, float] | None = None,
        topscorer_e_goals: Mapping[str, float] | None = None,
        champion_candidates: Sequence[object] = (),
        topscorer_candidates: Sequence[object] = (),
        prize_table: PrizeTable | None = None,
        tiebreakers: Sequence[str] | None = None,
        fifa_rank: Mapping[str, int] | None = None,
    ) -> tuple[EntryCandidate, FieldSimReport]:
        """End-to-end optimize: gate rules, build + score the field, then run the local search.

        For ``objective="ev"`` the field is optional (``field_model=None`` -> EV mode). For ``p_win`` /
        ``e_prize`` a ``field_model`` (+ ``champion_probs`` / ``topscorer_e_goals``) MUST be supplied; the
        functional refuses otherwise (``FieldRequiredError``). Deterministic given the settings' seed.
        """
        if not universes:
            raise OptimizerError("run: empty universe sample.")
        phase = entry0.phase
        assert_rules_ok(phase, rules, strict=self.settings.strict_rules)

        orientation, group_of_match, group_teams = fixture_geometry(draw, phase)
        player_goals_cache = precompute_player_goals(
            universes, team_shares, seed=self.settings.seed, crn=self.settings.crn
        )

        field_scores: np.ndarray | None = None
        if field_model is not None:
            if champion_probs is None or topscorer_e_goals is None:
                raise OptimizerError(
                    "run: a field_model requires champion_probs and topscorer_e_goals to sample opponents."
                )
            rng = np.random.default_rng(self.settings.seed)
            opponents = field_model.sample(
                self.settings.n_opponents,
                draw=draw,
                grids=grids,
                champion_probs=champion_probs,
                topscorer_e_goals=topscorer_e_goals,
                rng=rng,
            )
            field_scores = score_field(
                opponents,
                universes,
                rules,
                fixture_orientation=orientation,
                group_of_match=group_of_match,
                group_teams=group_teams,
                team_shares=team_shares,
                player_goals_cache=player_goals_cache,
                seed=self.settings.seed,
                crn=self.settings.crn,
                tiebreakers=tiebreakers,
                fifa_rank=fifa_rank,
            )

        cands = candidates_by_match(draw, grids, phase, rules, k=self.settings.candidate_k)

        return self.optimizer.optimize(
            entry0,
            universes=universes,
            field_scores=field_scores,
            rules=rules,
            objective=self.settings.objective,
            candidates_by_match=cands,
            fixture_orientation=orientation,
            group_of_match=group_of_match,
            group_teams=group_teams,
            team_shares=team_shares,
            player_goals_cache=player_goals_cache,
            champion_candidates=champion_candidates,
            topscorer_candidates=topscorer_candidates,
            prize_table=prize_table,
            tiebreakers=tiebreakers,
            fifa_rank=fifa_rank,
        )

    def score_entry(
        self,
        entry: EntryCandidate,
        universes: Sequence[RichUniverse],
        rules: ScoringRules,
        *,
        draw: FixtureDraw,
        team_shares: Mapping[str, Mapping[str, float]],
        tiebreakers: Sequence[str] | None = None,
        fifa_rank: Mapping[str, int] | None = None,
    ) -> np.ndarray:
        """Convenience: the ``S_e`` score vector for ``entry`` over the universes (gate + geometry done)."""
        assert_rules_ok(entry.phase, rules, strict=self.settings.strict_rules)
        orientation, group_of_match, group_teams = fixture_geometry(draw, entry.phase)
        return score_entry_over_sample(
            entry,
            universes,
            rules,
            fixture_orientation=orientation,
            group_of_match=group_of_match,
            group_teams=group_teams,
            team_shares=team_shares,
            seed=self.settings.seed,
            crn=self.settings.crn,
            tiebreakers=tiebreakers,
            fifa_rank=fifa_rank,
        )
