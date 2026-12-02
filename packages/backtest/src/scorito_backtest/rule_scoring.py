"""Score a built ``Entry`` against the ACTUAL verified Scorito rules on a past tournament's results.

This measures **realized Scorito points** for the EV machinery — it does NOT validate the pool-RANK
strategy. With 3 tournaments N=1 for any tournament-level claim (R6, LOCKED): the CLI prints a loud
disclaimer banner and this module never returns a rank or a P(win).

Components (each summed into ``RuleScoringResult.per_component``, which sums to ``total_points``):

  * ``scorelines``  — ``ScoringRules.points_for_match`` per ScorelinePick vs the realized 120-min score
    (KO shootouts excluded — WP7 §4). The rule kernel honors the verified non-stacking
    ``max(exact, toto)`` semantics, so flipping a constant in YAML recomputes with no code change.
  * ``standings``   — 25/position for each group position the entry's PREDICTED table got right vs the
    REALIZED table, both ranked with the verified tiebreaker order (max 100/group). Derived JOINTLY
    from the scoreline picks (WP7 / CLAUDE.md correctness watch-list), not match-by-match.
  * ``topscorers``  — Σ over picks of ``per_goal[phase][position] · realized_goals`` (own goals &
    shootout goals = 0). Requires a realized goal tally per player; if none is supplied this component
    is omitted (not silently zeroed into a misleading total).
  * ``champion``    — ``champion_bonus`` iff the ChampionPick team actually won the tournament.

Inputs are plain mappings (no martj42/pandas dep) so the leg is unit-testable on a toy tournament and
the package stays contracts+numpy only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import structlog
from scorito_contracts import Entry, RuleScoringResult, ScoringRules

from .errors import ResultJoinError

log = structlog.get_logger(__name__)

_WIN, _DRAW = 3, 1


@dataclass(frozen=True)
class RealizedResults:
    """The realized facts of a past tournament needed to score an Entry.

    All keyed by stable ids that match the Entry's picks. ``scorelines`` are 120-min results
    (shootouts excluded). ``groups`` maps group letter -> the iso3 teams; ``group_matches`` gives the
    realized (home_iso3, away_iso3) -> (home_goals, away_goals) for that group's round-robin (so the
    realized table can be ranked). ``player_goals`` is realized goals per player_id; ``champion_iso3``
    is the tournament winner. Optional fields degrade the corresponding component gracefully.
    """

    dataset: str
    scorelines: Mapping[str, tuple[int, int]]  # match_id -> (home_goals, away_goals)
    groups: Mapping[str, Sequence[str]] = field(default_factory=dict)  # "A" -> [iso3,...]
    group_matches: Mapping[str, Mapping[tuple[str, str], tuple[int, int]]] = field(
        default_factory=dict
    )  # group -> {(home_iso3, away_iso3): (hg, ag)}
    player_goals: Mapping[str, int] = field(default_factory=dict)  # player_id -> realized goals
    champion_iso3: str | None = None
    fifa_rank: Mapping[str, int] | None = None


# --------------------------------------------------------------------------- scorelines


def _score_scorelines(entry: Entry, results: RealizedResults, rules: ScoringRules) -> float:
    total = 0.0
    for pick in entry.scorelines:
        actual = results.scorelines.get(pick.match_id)
        if actual is None:
            raise ResultJoinError(
                f"No realized result for scoreline pick {pick.match_id!r} in dataset "
                f"{results.dataset!r} (cannot score; no silent zero)."
            )
        act_h, act_a = actual
        total += rules.points_for_match(
            entry.phase, pick.home_goals, pick.away_goals, act_h, act_a
        )
    return total


# --------------------------------------------------------------------------- standings


def _compute_table(
    teams: Sequence[str], outcome: Mapping[tuple[str, str], tuple[int, int]]
) -> dict[str, dict[str, int]]:
    table = {t: {"points": 0, "gf": 0, "ga": 0} for t in teams}
    for (home, away), (hg, ag) in outcome.items():
        if home not in table or away not in table:
            raise ResultJoinError(f"Group match {home} vs {away} references an unknown team.")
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
    return table


def _h2h(
    tied: Sequence[str], outcome: Mapping[tuple[str, str], tuple[int, int]]
) -> dict[str, dict[str, int]]:
    sub = {t: {"points": 0, "gf": 0, "ga": 0} for t in tied}
    s = set(tied)
    for (home, away), (hg, ag) in outcome.items():
        if home in s and away in s:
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
    return sub


def _sort_key(
    team: str,
    tied: Sequence[str],
    outcome: Mapping[tuple[str, str], tuple[int, int]],
    table: Mapping[str, dict[str, int]],
    tiebreakers: Sequence[str],
    fifa_rank: Mapping[str, int] | None,
) -> tuple:
    """Higher-is-better sort key for a team within a points-tied group (verified tiebreaker order).

    Mirrors WP2 ``standings._tiebreak_key`` so predicted/realized tables rank identically to the
    optimizer's view. Ties surviving all tiebreakers fall back to iso3 (deterministic, documented).
    """
    h = _h2h(tied, outcome)

    def gd(stat: dict[str, int]) -> int:
        return stat["gf"] - stat["ga"]

    key: list[float] = []
    for tb in tiebreakers:
        if tb == "h2h_points":
            key.append(float(h[team]["points"]))
        elif tb == "h2h_goal_difference":
            key.append(float(gd(h[team])))
        elif tb == "h2h_goals_scored":
            key.append(float(h[team]["gf"]))
        elif tb == "reapply_h2h_among_still_tied":
            key.extend([float(h[team]["points"]), float(gd(h[team])), float(h[team]["gf"])])
        elif tb == "overall_goal_difference":
            key.append(float(gd(table[team])))
        elif tb == "overall_goals_scored":
            key.append(float(table[team]["gf"]))
        elif tb == "fifa_ranking":
            r = fifa_rank.get(team) if fifa_rank else None
            key.append(-float(r) if r is not None else 0.0)
        else:
            raise ResultJoinError(f"Unknown tiebreaker token in scoring_rules.yaml: {tb!r}")
    return tuple(key)


def rank_group(
    teams: Sequence[str],
    outcome: Mapping[tuple[str, str], tuple[int, int]],
    tiebreakers: Sequence[str],
    fifa_rank: Mapping[str, int] | None = None,
) -> list[str]:
    """Deterministic finishing order (1st..4th) for a concrete group table.

    Sorts by overall points, then the verified tiebreaker key, then iso3 as the final deterministic
    fallback. Returns the ordered iso3 list.
    """
    table = _compute_table(teams, outcome)

    def composite(t: str) -> tuple:
        # All higher-is-better: overall points, then the verified tiebreaker key, then a deterministic
        # iso3 fallback (negated codepoints so the smaller iso3 ranks higher under reverse=True).
        tail = tuple(-ord(c) for c in t)
        return (float(table[t]["points"]),) + _sort_key(
            t, teams, outcome, table, tiebreakers, fifa_rank
        ) + tail

    return sorted(teams, key=composite, reverse=True)


def _predicted_outcome_from_picks(
    entry: Entry,
    group: str,
    group_match_ids: Sequence[str],
    orientation: Mapping[str, tuple[str, str]],
) -> dict[tuple[str, str], tuple[int, int]]:
    """Predicted group table: for each group match_id, the entry's predicted scoreline under its
    realized (home_iso3, away_iso3) orientation."""
    picks = {p.match_id: p for p in entry.scorelines}
    out: dict[tuple[str, str], tuple[int, int]] = {}
    for mid in group_match_ids:
        pick = picks.get(mid)
        if pick is None:
            raise ResultJoinError(
                f"Standings: entry has no scoreline pick for group-{group} match {mid!r}."
            )
        ho = orientation.get(mid)
        if ho is None:
            raise ResultJoinError(f"Standings: no orientation for group-{group} match {mid!r}.")
        out[ho] = (pick.home_goals, pick.away_goals)
    return out


def score_standings_with_orientation(
    entry: Entry,
    results: RealizedResults,
    rules: ScoringRules,
    *,
    group_orientation: Mapping[str, Mapping[str, tuple[str, str]]],
) -> float | None:
    """Standings component given an explicit per-group {match_id -> (home_iso3, away_iso3)} map.

    Builds the realized table from ``results.group_matches`` and the predicted table from the entry's
    picks (same orientation), ranks both with the verified tiebreaker order, and awards ``per_position``
    per matched finishing slot (capped at ``max_per_group``). Returns None if standings inputs absent.
    """
    if not results.groups or not results.group_matches or not group_orientation:
        return None

    per_pos = rules.standings_per_position.value
    max_per_group = rules.standings_max_per_group
    tiebreakers = rules.standings_tiebreakers
    total = 0.0

    for group, teams in results.groups.items():
        realized_outcome = results.group_matches.get(group)
        orient = group_orientation.get(group)
        if not realized_outcome or not orient:
            raise ResultJoinError(
                f"Standings: group {group!r} missing realized matches or orientation map."
            )
        predicted_outcome = _predicted_outcome_from_picks(
            entry, group, list(orient.keys()), orient
        )
        realized_order = rank_group(teams, realized_outcome, tiebreakers, results.fifa_rank)
        predicted_order = rank_group(teams, predicted_outcome, tiebreakers, results.fifa_rank)
        correct = sum(1 for r, p in zip(realized_order, predicted_order, strict=True) if r == p)
        group_pts = min(correct * per_pos, float(max_per_group))
        total += group_pts
        log.info(
            "rule_scoring.standings_group",
            dataset=results.dataset,
            group=group,
            correct_positions=correct,
            points=group_pts,
        )
    return total


# --------------------------------------------------------------------------- topscorers


def _score_topscorers(entry: Entry, results: RealizedResults, rules: ScoringRules) -> float | None:
    if not results.player_goals:
        return None
    total = 0.0
    for pick in entry.topscorers:
        goals = results.player_goals.get(pick.player.player_id, 0)
        per_goal = rules.per_goal_points(pick.phase, pick.player.position)
        total += per_goal * goals
    return total


# --------------------------------------------------------------------------- champion


def _score_champion(entry: Entry, results: RealizedResults, rules: ScoringRules) -> float | None:
    if entry.champion is None or results.champion_iso3 is None:
        return None
    won = entry.champion.team.iso3 == results.champion_iso3
    return rules.champion_bonus.value if won else 0.0


# --------------------------------------------------------------------------- public


def score_entry(
    entry: Entry,
    results: RealizedResults,
    rules: ScoringRules,
    *,
    group_orientation: Mapping[str, Mapping[str, tuple[str, str]]] | None = None,
) -> RuleScoringResult:
    """Score ``entry`` against the actual ``rules`` on ``results`` -> RuleScoringResult.

    ``per_component`` contains only the components that could be scored (missing inputs OMIT a
    component rather than zero it into a misleading total); the present components sum to
    ``total_points``. ``scoring_rules_digest`` hashes the rule constants used (reproducibility).
    """
    components: dict[str, float] = {}
    components["scorelines"] = _score_scorelines(entry, results, rules)

    standings = (
        score_standings_with_orientation(
            entry, results, rules, group_orientation=group_orientation
        )
        if group_orientation is not None
        else None
    )
    if standings is not None:
        components["standings"] = standings

    topscorers = _score_topscorers(entry, results, rules)
    if topscorers is not None:
        components["topscorers"] = topscorers

    champion = _score_champion(entry, results, rules)
    if champion is not None:
        components["champion"] = champion

    total = sum(components.values())
    digest = _rules_digest(entry, rules)
    log.info(
        "rule_scoring.result",
        dataset=results.dataset,
        total_points=total,
        components=components,
    )
    return RuleScoringResult(
        dataset=results.dataset,
        scoring_rules_digest=digest,
        total_points=total,
        per_component=components,
    )


def _rules_digest(entry: Entry, rules: ScoringRules) -> str:
    """A stable hash of the scoring constants the entry's phase depends on (reproducibility)."""
    phase = entry.phase
    payload = {
        "phase": phase.value,
        "exact": rules.exact_points(phase),
        "toto": rules.toto_points(phase),
        "stack": rules.exact_and_toto_stack.value,
        "standings_per_position": rules.standings_per_position.value,
        "champion_bonus": rules.champion_bonus.value,
        "per_goal": {
            p.value: rules.per_goal_points(phase, p)
            for p in rules.topscorer_per_goal.get(phase, {})
        },
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
