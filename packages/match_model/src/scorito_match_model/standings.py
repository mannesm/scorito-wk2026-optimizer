"""Group-standings probabilities from the 6 group-stage ScoreGrids.

A group is a closed 6-match system (4 teams, each plays 3). Each match's ScoreGrid gives the full
scoreline distribution; we either **enumerate** the joint (with a per-side goal cap so the truncated
mass is negligible) or **Monte-Carlo sample** it, ranking each realized table with the VERIFIED
WC2026 tiebreaker order from ``ScoringRules.standings_tiebreakers``:

    h2h_points -> h2h_goal_difference -> h2h_goals_scored
    -> reapply_h2h_among_still_tied -> overall_goal_difference -> overall_goals_scored -> fifa_ranking

Ties that survive all tiebreakers (e.g. equal FIFA rank, or no fifa_ranking provided) split their
probability mass evenly across the affected positions (documented MVP approximation).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

import numpy as np
import structlog
from scorito_contracts import GroupStandingProbs, ScoreGrid, TeamRef

from .config import MatchModelSettings, get_match_model_settings
from .errors import StandingsError

log = structlog.get_logger(__name__)

# Verified tiebreaker tokens (config/scoring_rules.yaml standings.tiebreakers).
TB_H2H_POINTS = "h2h_points"
TB_H2H_GD = "h2h_goal_difference"
TB_H2H_GOALS = "h2h_goals_scored"
TB_REAPPLY_H2H = "reapply_h2h_among_still_tied"
TB_OVERALL_GD = "overall_goal_difference"
TB_OVERALL_GOALS = "overall_goals_scored"
TB_FIFA = "fifa_ranking"

_WIN, _DRAW = 3, 1


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _round_robin_pairs(teams: list[str]) -> list[tuple[str, str]]:
    return list(itertools.combinations(teams, 2))


def _scoreline_support(
    grid: ScoreGrid,
    cap: int,
    *,
    max_scorelines: int | None = None,
    mass_threshold: float = 1.0,
) -> list[tuple[int, int, float]]:
    """Most-probable (home_goals, away_goals, prob) scorelines, renormalized to sum 1.

    Restricts to cells within `cap` goals/side, then keeps the top cells (by probability) until
    `mass_threshold` of the (capped) mass is covered, never exceeding `max_scorelines`. Renormalizes
    the kept cells to sum to 1 so the joint enumeration stays a proper distribution. This keeps the
    6-match joint tractable (~k^6) while truncated mass stays negligible.
    """
    rows = []
    n = len(grid.matrix)
    hi = min(cap + 1, n)
    total = 0.0
    for h in range(hi):
        row = grid.matrix[h]
        wj = min(cap + 1, len(row))
        for a in range(wj):
            p = row[a]
            if p > 0:
                rows.append((h, a, p))
                total += p
    if total <= 0:
        raise StandingsError("A group grid has no probability mass within the goal cap.")
    rows.sort(key=lambda r: r[2], reverse=True)
    kept: list[tuple[int, int, float]] = []
    acc = 0.0
    for h, a, p in rows:
        kept.append((h, a, p))
        acc += p
        if acc / total >= mass_threshold:
            break
        if max_scorelines is not None and len(kept) >= max_scorelines:
            break
    kept_total = sum(p for (_h, _a, p) in kept)
    return [(h, a, p / kept_total) for (h, a, p) in kept]


def _compute_table(
    teams: list[str],
    outcome: dict[tuple[str, str], tuple[int, int]],
) -> dict[str, dict[str, int]]:
    """Build per-team {points, gf, ga, gd} from a realized set of match scorelines.

    `outcome[(home, away)] = (home_goals, away_goals)`.
    """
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
    tied: list[str],
    outcome: dict[tuple[str, str], tuple[int, int]],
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
    tied: list[str],
    outcome: dict[tuple[str, str], tuple[int, int]],
    table: dict[str, dict[str, int]],
    tiebreakers: Sequence[str],
    fifa_rank: Mapping[str, int] | None,
) -> tuple:
    """Sort key (higher is better) for `team` among the `tied` group, per the tiebreaker order.

    Returns a tuple of floats; standard descending sort ranks the team. Tokens not recognized are
    skipped. ``reapply_h2h_among_still_tied`` is handled structurally by recomputing h2h among the
    currently-tied subset, so it contributes the same h2h triple again.
    """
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
            # re-apply h2h points/gd/goals among the still-tied subset
            key.extend(
                [float(h2h[team]["points"]), float(h2h[team]["gd"]), float(h2h[team]["gf"])]
            )
        elif tb == TB_OVERALL_GD:
            key.append(float(table[team]["gd"]))
        elif tb == TB_OVERALL_GOALS:
            key.append(float(table[team]["gf"]))
        elif tb == TB_FIFA:
            # lower FIFA rank number = better; negate so higher key = better. Missing -> 0 (neutral).
            r = fifa_rank.get(team) if fifa_rank else None
            key.append(-float(r) if r is not None else 0.0)
        else:
            raise StandingsError(f"Unknown tiebreaker token: {tb!r}")
    return tuple(key)


def _rank_table(
    teams: list[str],
    outcome: dict[tuple[str, str], tuple[int, int]],
    tiebreakers: Sequence[str],
    fifa_rank: Mapping[str, int] | None,
) -> list[list[str]]:
    """Rank teams into ordered position-buckets; a bucket with >1 team is an unresolved tie.

    Returns a list of buckets in finishing order. Teams in the same bucket share their positions'
    probability mass evenly (handled by the caller).
    """
    table = _compute_table(teams, outcome)

    # First: sort by overall points descending into tied groups.
    by_points: dict[int, list[str]] = {}
    for t in teams:
        by_points.setdefault(table[t]["points"], []).append(t)

    buckets: list[list[str]] = []
    for pts in sorted(by_points, reverse=True):
        group = by_points[pts]
        if len(group) == 1:
            buckets.append(group)
            continue
        # resolve within this points-tied group using the tiebreaker order
        buckets.extend(_resolve_tie(group, outcome, table, tiebreakers, fifa_rank))
    return buckets


def _resolve_tie(
    tied: list[str],
    outcome: dict[tuple[str, str], tuple[int, int]],
    table: dict[str, dict[str, int]],
    tiebreakers: Sequence[str],
    fifa_rank: Mapping[str, int] | None,
) -> list[list[str]]:
    """Order a points-tied group via tiebreakers; returns ordered buckets (ties remain grouped)."""
    keyed = {t: _tiebreak_key(t, tied, outcome, table, tiebreakers, fifa_rank) for t in tied}
    # group by identical key, ordered descending
    by_key: dict[tuple, list[str]] = {}
    for t in tied:
        by_key.setdefault(keyed[t], []).append(t)
    return [by_key[k] for k in sorted(by_key, reverse=True)]


def _accumulate(
    teams: list[str],
    buckets: list[list[str]],
    prob: float,
    acc: dict[str, list[float]],
) -> None:
    """Add `prob` mass to position probabilities, splitting ties evenly across their positions."""
    pos = 0
    for bucket in buckets:
        size = len(bucket)
        share = prob / size
        # this bucket occupies positions [pos, pos+size)
        for team in bucket:
            for p in range(pos, pos + size):
                acc[team][p] += share
        pos += size


def group_standings(
    group: str,
    teams: list[TeamRef],
    grids: Mapping[tuple[str, str], ScoreGrid],
    tiebreakers: Sequence[str],
    *,
    fifa_rank: Mapping[str, int] | None = None,
    settings: MatchModelSettings | None = None,
) -> GroupStandingProbs:
    """Compute P(team finishes 1st/2nd/3rd/4th) for a 4-team group.

    ``grids`` keys are unordered team-pair tuples ``(iso3_a, iso3_b)`` (a<=b); the grid orientation
    is home=first-iso3-in-its-match. We treat each grid as home=the team whose iso3 is the grid key's
    first element — orientation is recorded by the key, so the caller must build keys consistently
    (see ``MatchModelService.standings``). Raises StandingsError on a malformed group.
    """
    settings = settings or get_match_model_settings()
    iso = [t.iso3 for t in teams]
    if len(iso) != 4:
        raise StandingsError(f"Group {group} must have exactly 4 teams; got {len(iso)}.")

    pairs = _round_robin_pairs(iso)
    # validate we have all 6 grids
    norm_grids: dict[tuple[str, str], ScoreGrid] = {}
    for a, b in pairs:
        key = _pair_key(a, b)
        if key not in grids:
            raise StandingsError(f"Group {group} missing grid for pair {key}.")
        norm_grids[key] = grids[key]
    if len(grids) != len(pairs):
        extra = set(grids) - {(_pair_key(a, b)) for a, b in pairs}
        if extra:
            raise StandingsError(f"Group {group} has unexpected grid pairs: {sorted(extra)}.")

    acc: dict[str, list[float]] = {t: [0.0, 0.0, 0.0, 0.0] for t in iso}

    if settings.standings_method == "enumerate":
        _standings_enumerate(iso, pairs, norm_grids, tiebreakers, fifa_rank, settings, acc)
        method = "enumerate"
    elif settings.standings_method == "simulate":
        _standings_simulate(iso, pairs, norm_grids, tiebreakers, fifa_rank, settings, acc)
        method = "simulate"
    else:
        raise StandingsError(f"Unknown standings_method: {settings.standings_method!r}")

    probs: dict[str, tuple[float, float, float, float]] = {
        t: (acc[t][0], acc[t][1], acc[t][2], acc[t][3]) for t in iso
    }
    _validate_probs(group, probs)
    log.info("group_standings", group=group, method=method, teams=iso)
    return GroupStandingProbs(
        group=group,
        probs=probs,
        method=method,
        tiebreakers=tuple(tiebreakers),
        provenance=("match_model.standings",),
    )


def _standings_enumerate(
    iso: list[str],
    pairs: list[tuple[str, str]],
    grids: Mapping[tuple[str, str], ScoreGrid],
    tiebreakers: Sequence[str],
    fifa_rank: Mapping[str, int] | None,
    settings: MatchModelSettings,
    acc: dict[str, list[float]],
) -> None:
    cap = settings.standings_goal_cap
    supports = []
    pair_order = []
    for a, b in pairs:
        key = _pair_key(a, b)
        # orientation: home = key[0], away = key[1]
        supports.append(
            _scoreline_support(
                grids[key],
                cap,
                max_scorelines=settings.standings_max_scorelines,
                mass_threshold=settings.standings_mass_threshold,
            )
        )
        pair_order.append(key)

    for combo in itertools.product(*supports):
        prob = 1.0
        outcome: dict[tuple[str, str], tuple[int, int]] = {}
        for (home, away), (hg, ag, p) in zip(pair_order, combo, strict=True):
            prob *= p
            outcome[(home, away)] = (hg, ag)
        if prob <= 0:
            continue
        buckets = _rank_table(iso, outcome, tiebreakers, fifa_rank)
        _accumulate(iso, buckets, prob, acc)


def _standings_simulate(
    iso: list[str],
    pairs: list[tuple[str, str]],
    grids: Mapping[tuple[str, str], ScoreGrid],
    tiebreakers: Sequence[str],
    fifa_rank: Mapping[str, int] | None,
    settings: MatchModelSettings,
    acc: dict[str, list[float]],
) -> None:
    rng = np.random.default_rng(settings.standings_seed)
    cap = settings.standings_goal_cap
    n = settings.standings_sim_draws

    pair_order = [_pair_key(a, b) for a, b in pairs]
    # precompute flat (h,a) outcome arrays + probabilities per match
    flat_outcomes: list[list[tuple[int, int]]] = []
    flat_probs: list[np.ndarray] = []
    for key in pair_order:
        support = _scoreline_support(grids[key], cap)
        flat_outcomes.append([(h, a) for (h, a, _p) in support])
        flat_probs.append(np.array([p for (_h, _a, p) in support], dtype=float))

    weight = 1.0 / n
    for _ in range(n):
        outcome: dict[tuple[str, str], tuple[int, int]] = {}
        for (home, away), outs, probs in zip(pair_order, flat_outcomes, flat_probs, strict=True):
            idx = rng.choice(len(outs), p=probs)
            outcome[(home, away)] = outs[idx]
        buckets = _rank_table(iso, outcome, tiebreakers, fifa_rank)
        _accumulate(iso, buckets, weight, acc)


def _validate_probs(group: str, probs: Mapping[str, tuple[float, float, float, float]]) -> None:
    teams = list(probs)
    for t in teams:
        row = probs[t]
        if abs(sum(row) - 1.0) > 1e-6:
            raise StandingsError(f"Group {group} team {t} row sums to {sum(row)} (!=1).")
    for col in range(4):
        s = sum(probs[t][col] for t in teams)
        if abs(s - 1.0) > 1e-6:
            raise StandingsError(f"Group {group} position {col + 1} column sums to {s} (!=1).")
