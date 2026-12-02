"""Stage-2: couple the 6 per-match picks in a group through the implied final table.

Group-standings points (verified: 25 per correct final position, max 100/group) depend on the
*joint* set of 6 chosen scorelines, because they determine the implied final table. So per-match
EV-optimal picks can be jointly suboptimal: a slightly-less-likely scoreline in one match can make
the implied table match reality more often and earn standings points.

We score the PREDICTED table (the deterministic table implied by our 6 chosen scorelines, ranked by
the verified tiebreaker order) against the TRUE per-team position distribution supplied as a
``GroupStandingProbs`` input (computed by WP2 from the grids — the actual-outcome distribution).
Concretely, for a predicted table that puts team T in position ``pos(T)``:

    E[standings points] = standings_per_position * sum_over_teams  P(T actually finishes pos(T))
                          (capped at standings_max_per_group)

where ``P(T finishes k)`` is ``GroupStandingProbs.probs[T][k]``. This matches Scorito's "per-team
final-position correctness" scoring — each team you place correctly is worth 25, independent of the
others, so the EV is a simple sum of per-team hit probabilities. We do NOT import WP2's ranker; the
deterministic ranker here re-implements the verified tiebreaker chain on a single realized table.

Local search: start from stage-1 picks; repeatedly try swapping a match's pick to one of its top-k EV
alternatives; accept iff TOTAL EV = sum(match EV) + standings EV strictly improves. Stop at a local
optimum. Groups are independent, so this runs group-by-group.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import structlog
from scorito_contracts import GroupStandingProbs, Phase, ScoreGrid, ScoringRules

from .config import ScorelinesSettings, get_scorelines_settings
from .errors import IncompleteFixtureError
from .ev import expected_points, expected_points_for_pick, rank_surface

log = structlog.get_logger(__name__)

# Verified tiebreaker tokens (config/scoring_rules.yaml standings.tiebreakers). Mirrors WP2's tokens
# but re-implemented locally so WP3 does not import scorito_match_model (avoids its heavy deps).
TB_H2H_POINTS = "h2h_points"
TB_H2H_GD = "h2h_goal_difference"
TB_H2H_GOALS = "h2h_goals_scored"
TB_REAPPLY_H2H = "reapply_h2h_among_still_tied"
TB_OVERALL_GD = "overall_goal_difference"
TB_OVERALL_GOALS = "overall_goals_scored"
TB_FIFA = "fifa_ranking"

_WIN, _DRAW = 3, 1


# --------------------------------------------------------------------------- table ranking


def _compute_table(
    teams: Sequence[str],
    outcome: Mapping[tuple[str, str], tuple[int, int]],
) -> dict[str, dict[str, int]]:
    """Per-team {points, gf, ga, gd} from realized scorelines; ``outcome[(home, away)] = (hg, ag)``."""
    table = {t: {"points": 0, "gf": 0, "ga": 0, "gd": 0} for t in teams}
    for (home, away), (hg, ag) in outcome.items():
        table[home]["gf"] += hg
        table[home]["ga"] += ag
        table[away]["gf"] += ag
        table[away]["ga"] += hg
        if hg > ag:
            table[home]["points"] += _WIN
        elif hg < ag:
            table[away]["points"] += _WIN
        else:
            table[home]["points"] += _DRAW
            table[away]["points"] += _DRAW
    for t in teams:
        table[t]["gd"] = table[t]["gf"] - table[t]["ga"]
    return table


def _h2h_stats(
    tied: Sequence[str],
    outcome: Mapping[tuple[str, str], tuple[int, int]],
) -> dict[str, dict[str, int]]:
    """Head-to-head sub-table restricted to matches *among* the tied teams."""
    sub = {t: {"points": 0, "gf": 0, "ga": 0, "gd": 0} for t in tied}
    tied_set = set(tied)
    for (home, away), (hg, ag) in outcome.items():
        if home in tied_set and away in tied_set:
            sub[home]["gf"] += hg
            sub[home]["ga"] += ag
            sub[away]["gf"] += ag
            sub[away]["ga"] += hg
            if hg > ag:
                sub[home]["points"] += _WIN
            elif hg < ag:
                sub[away]["points"] += _WIN
            else:
                sub[home]["points"] += _DRAW
                sub[away]["points"] += _DRAW
    for t in tied:
        sub[t]["gd"] = sub[t]["gf"] - sub[t]["ga"]
    return sub


def _tiebreak_key(
    team: str,
    tied: Sequence[str],
    outcome: Mapping[tuple[str, str], tuple[int, int]],
    table: Mapping[str, dict[str, int]],
    tiebreakers: Sequence[str],
    fifa_rank: Mapping[str, int] | None,
) -> tuple[float, ...]:
    """Descending sort key for ``team`` among ``tied``, per the verified tiebreaker order."""
    h2h = _h2h_stats(tied, outcome)
    key: list[float] = []
    for tb in tiebreakers:
        if tb == TB_H2H_POINTS:
            key.append(float(h2h[team]["points"]))
        elif tb == TB_H2H_GD:
            key.append(float(h2h[team]["gd"]))
        elif tb == TB_H2H_GOALS:
            key.append(float(h2h[team]["gf"]))
        elif tb == TB_REAPPLY_H2H:
            key.extend(
                [float(h2h[team]["points"]), float(h2h[team]["gd"]), float(h2h[team]["gf"])]
            )
        elif tb == TB_OVERALL_GD:
            key.append(float(table[team]["gd"]))
        elif tb == TB_OVERALL_GOALS:
            key.append(float(table[team]["gf"]))
        elif tb == TB_FIFA:
            r = fifa_rank.get(team) if fifa_rank else None
            key.append(-float(r) if r is not None else 0.0)
        else:
            raise IncompleteFixtureError(f"Unknown tiebreaker token: {tb!r}")
    return tuple(key)


def predicted_table(
    teams: Sequence[str],
    outcome: Mapping[tuple[str, str], tuple[int, int]],
    tiebreakers: Sequence[str],
    *,
    fifa_rank: Mapping[str, int] | None = None,
) -> list[str]:
    """Deterministic finishing order (position 0 = 1st) for one realized set of scorelines.

    Teams that remain exactly tied after every tiebreaker are ordered by iso3 (stable, deterministic)
    so the predicted table is reproducible — a documented MVP last-resort tie-break.
    """
    table = _compute_table(teams, outcome)
    by_points: dict[int, list[str]] = {}
    for t in teams:
        by_points.setdefault(table[t]["points"], []).append(t)

    order: list[str] = []
    for pts in sorted(by_points, reverse=True):
        bucket = by_points[pts]
        if len(bucket) == 1:
            order.append(bucket[0])
            continue
        keyed = {t: _tiebreak_key(t, bucket, outcome, table, tiebreakers, fifa_rank) for t in bucket}
        # higher key first; final deterministic fallback = iso3 ascending
        bucket_sorted = sorted(bucket, key=lambda t: (keyed[t], tuple(-ord(c) for c in t)), reverse=True)
        order.extend(bucket_sorted)
    return order


# --------------------------------------------------------------------------- standings EV


def standings_ev(
    predicted_order: Sequence[str],
    standing_probs: GroupStandingProbs,
    rules: ScoringRules,
) -> float:
    """E[standings points] = per_position * sum_team P(team finishes at its predicted position).

    Capped at ``standings_max_per_group``. ``standing_probs.probs[team] = (P1, P2, P3, P4)``.
    """
    per_pos = rules.standings_per_position.value
    total = 0.0
    for pos, team in enumerate(predicted_order):
        row = standing_probs.probs.get(team)
        if row is None:
            raise IncompleteFixtureError(
                f"GroupStandingProbs is missing team {team!r} (group {standing_probs.group})."
            )
        if pos >= len(row):
            raise IncompleteFixtureError(
                f"Predicted table has position {pos} but probs row for {team!r} has {len(row)} slots."
            )
        total += per_pos * row[pos]
    cap = float(rules.standings_max_per_group)
    return min(total, cap)


# --------------------------------------------------------------------------- local search


def _group_outcome(
    picks: Sequence[tuple[int, int]],
    orientations: Sequence[tuple[str, str]],
) -> dict[tuple[str, str], tuple[int, int]]:
    """Map aligned picks + (home_iso, away_iso) orientations to ``{(home, away): (hg, ag)}``."""
    return {
        orientations[i]: picks[i] for i in range(len(picks))
    }


def couple_group(
    *,
    picks: Sequence[tuple[int, int]],
    grids: Sequence[ScoreGrid],
    orientations: Sequence[tuple[str, str]],
    teams: Sequence[str],
    phase: Phase,
    rules: ScoringRules,
    standing_probs: GroupStandingProbs,
    fifa_rank: Mapping[str, int] | None = None,
    settings: ScorelinesSettings | None = None,
) -> tuple[list[tuple[int, int]], float, float]:
    """Coordinate-ascent local search over one group's 6 picks.

    ``picks``/``grids``/``orientations`` are aligned (one entry per group match). ``orientations[i]``
    is ``(home_iso3, away_iso3)`` for match ``i`` (the grid's home/away orientation). Starts from the
    given (stage-1) picks; tries swapping each match to one of its top-k EV alternatives; accepts iff
    TOTAL EV = sum(match EV) + standings EV strictly improves. Returns
    ``(coupled_picks, coupled_total_ev, naive_total_ev)``.
    """
    settings = settings or get_scorelines_settings()
    n = len(picks)
    if not (len(grids) == len(orientations) == n):
        raise IncompleteFixtureError(
            f"picks/grids/orientations length mismatch: {n}/{len(grids)}/{len(orientations)}"
        )

    tiebreakers = standing_probs.tiebreakers or rules.standings_tiebreakers

    # Per-match EV surface (cached) + ranked candidate lists (top-k by EV).
    surfaces = [expected_points(g, phase, rules, settings=settings) for g in grids]
    ranked = [rank_surface(s) for s in surfaces]
    candidates: list[list[tuple[int, int]]] = [
        [(h, a) for (h, a, _ev) in r[: settings.coupling_candidates_k]] for r in ranked
    ]
    # Ensure the current pick is always a candidate (it is the stage-1 argmax, so normally is).
    cur: list[tuple[int, int]] = [tuple(p) for p in picks]  # type: ignore[misc]
    for i in range(n):
        if cur[i] not in candidates[i]:
            candidates[i] = [cur[i], *candidates[i]]

    def match_ev(i: int, pick: tuple[int, int]) -> float:
        return expected_points_for_pick(pick, grids[i], phase, rules)

    def total_ev(state: Sequence[tuple[int, int]]) -> float:
        match_total = sum(match_ev(i, state[i]) for i in range(n))
        outcome = _group_outcome(state, orientations)
        order = predicted_table(teams, outcome, tiebreakers, fifa_rank=fifa_rank)
        return match_total + standings_ev(order, standing_probs, rules)

    naive_total = total_ev(cur)
    best_total = naive_total

    for _ in range(settings.local_search_iters):
        improved = False
        for i in range(n):
            for cand in candidates[i]:
                if cand == cur[i]:
                    continue
                trial = list(cur)
                trial[i] = cand
                t_total = total_ev(trial)
                if t_total > best_total + settings.coupling_min_improvement:
                    cur[i] = cand
                    best_total = t_total
                    improved = True
        if not improved:
            break

    log.info(
        "couple_group",
        group=standing_probs.group,
        naive_total_ev=naive_total,
        coupled_total_ev=best_total,
        gain=best_total - naive_total,
    )
    return cur, best_total, naive_total
