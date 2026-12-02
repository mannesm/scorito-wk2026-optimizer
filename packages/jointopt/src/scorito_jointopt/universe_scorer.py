"""The universe entry scorer + the per-player goal sampler (ADR-0012 §2).

``score_entry_on_universe`` computes our Scorito total ``S(e, ω)`` for ONE simulated ``RichUniverse``,
reusing the VERIFIED rule kernels (``ScoringRules.points_for_match`` for the 72 scorelines, the
``scorelines.predicted_table`` tiebreaker chain against the realized table for standings, the per-goal ×
positional multiplier for topscorers, ``champion_bonus`` for the champion). Vectorized over an
``N``-universe sample it yields the score vector ``S_e ∈ ℝ^N`` — the empirical distribution of our total,
the single source of truth for every objective (EV = ``mean(S_e)``).

ORIENTATION CORRECTNESS (critical — a silent home/away swap corrupts the score): a ``ScorelinePick`` is
matched to its realized result by the UNORDERED team pair, then RE-ORIENTED to the pick's home/away before
scoring. ``RichUniverse.group_results`` records each match in the orientation the sim played it (host teams
home in their home group); we flip the realized ``(home_goals, away_goals)`` when the recorded home team is
the pick's away team. A dedicated test proves swapping a pick's home/away yields the swapped score.

PER-PLAYER GOALS (the one genuinely new modeling piece, ADR-0012 §1 / WP9 §4): the sim is team-level. We
attribute a team's realized ``group_goals[team]`` to its players via a MULTINOMIAL with probabilities ∝
each player's E[goals] share (WP4 anytime-scorer E[goals]; penalty/set-piece flags already fold into
E[goals]). It is CRN-driven (the SAME ``child_rng(seed, k)`` family) so universes stay paired across
candidate entries, and its EXPECTED per-player goals equal ``share_p × E[team group goals]`` — the property
that makes EV recover (a test asserts it). For EV the attribution is irrelevant (``E[sum] = sum[E]``); it
only shapes the joint tail that ``p_win`` exploits.

TOPSCORER RULE (cited): ``config/scoring_rules.yaml`` topscorers.GROUP — "score across that team's 3 group
matches", per-goal value by position. The score is ``per_goal_points(phase, position) × (that player's
realized goals)`` for EACH of the picked topscorers, summed. This is the "points per goal for each of your N
picked topscorers" reading (every picked topscorer's goals count, not only a single realized top scorer).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import structlog
from scorito_contracts import ScoringRules
from scorito_scorelines import predicted_table
from scorito_tournament import RichUniverse
from scorito_tournament.simulate import child_rng

from .errors import MissingGroupTeamsError, ScoringShareError, UniverseScoringError
from .types import EntryCandidate, normalized_shares

log = structlog.get_logger(__name__)


# --------------------------------------------------------------------------- player-goal sampler


def build_team_shares(
    e_goals_shares: Mapping[str, float],
    players_by_team: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, float]]:
    """Normalize per-player E[goals] into a per-team scoring-share map ``team -> {player_id: s_p}``.

    ``e_goals_shares[player_id]`` is the player's (un-normalized) E[goals] weight; ``players_by_team``
    lists each team's player_ids. Within each team the shares are normalized to sum to 1 (an all-zero
    team falls back to a uniform split — its goals are still attributed, never dropped). Raises
    :class:`ScoringShareError` if a listed player has no E[goals] weight (no silent zero-fill of a real
    decision input).
    """
    out: dict[str, dict[str, float]] = {}
    for team, players in players_by_team.items():
        if not players:
            continue
        raw: dict[str, float] = {}
        for pid in players:
            if pid not in e_goals_shares:
                raise ScoringShareError(
                    f"Player {pid!r} (team {team!r}) has no E[goals] share in e_goals_shares."
                )
            raw[pid] = float(e_goals_shares[pid])
        out[team] = normalized_shares(raw)
    return out


def sample_player_goals(
    universe: RichUniverse,
    team_shares: Mapping[str, Mapping[str, float]],
    rng: np.random.Generator,
) -> dict[str, int]:
    """Attribute each team's realized group goals to its players via a per-team MULTINOMIAL.

    ``team_shares[team] = {player_id: s_p}`` (sums to ~1 per team). For each team we draw a multinomial
    of ``universe.group_goals[team]`` trials with the player shares as cell probabilities, so the goals
    sum back exactly to the team's realized goals and ``E[goals_p] = group_goals[team] * s_p``.

    MUST be driven by an RNG from the SAME ``child_rng(seed, k)`` family as the universe (CRN), so the
    attribution is paired across candidate entries (use :func:`player_goals_for_universe`).
    """
    out: dict[str, int] = {}
    # Deterministic team order so a fixed rng gives a fixed result regardless of dict insertion order.
    for team in sorted(team_shares):
        n_goals = int(universe.group_goals.get(team, 0))
        shares = team_shares[team]
        pids = sorted(shares)  # deterministic cell order
        if not pids:
            continue
        probs = np.array([shares[p] for p in pids], dtype=float)
        s = probs.sum()
        if s <= 0.0:  # pragma: no cover - normalized_shares guarantees a positive sum
            probs = np.full(len(pids), 1.0 / len(pids))
        else:
            probs = probs / s
        if n_goals <= 0:
            for p in pids:
                out[p] = 0
            continue
        counts = rng.multinomial(n_goals, probs)
        for p, c in zip(pids, counts, strict=True):
            out[p] = int(c)
    return out


def player_goals_for_universe(
    universe: RichUniverse,
    sim_index: int,
    team_shares: Mapping[str, Mapping[str, float]],
    *,
    seed: int,
    crn: bool = True,
) -> dict[str, int]:
    """CRN per-universe player goals: derive a child RNG from ``(seed, sim_index)`` and sample.

    Uses a DISTINCT seed offset from the tournament sim so the multinomial draw does not consume the
    tournament's RNG stream, while staying in the same deterministic ``child_rng`` family (so universe #k
    reproduces identical player goals for any candidate entry — the CRN pairing the optimizer needs).
    """
    rng = child_rng(seed + _PLAYER_GOAL_SEED_OFFSET, sim_index, crn)
    return sample_player_goals(universe, team_shares, rng)


# Offset added to the base seed for the player-goal RNG so it does not alias the tournament RNG stream
# while staying in the deterministic child_rng(seed, k) family (CRN preserved across candidate entries).
_PLAYER_GOAL_SEED_OFFSET: int = 1_000_003


# --------------------------------------------------------------------------- the universe scorer


def _result_index(
    group_results: Iterable[tuple[str, str, int, int, str]],
) -> dict[frozenset[str], tuple[str, int, int]]:
    """Index realized group matches by UNORDERED team pair -> (recorded_home, home_goals, away_goals)."""
    index: dict[frozenset[str], tuple[str, int, int]] = {}
    for home, away, hg, ag, _group in group_results:
        index[frozenset({home, away})] = (home, hg, ag)
    return index


def _oriented_result(
    pick_home: str, pick_away: str, recorded_home: str, hg: int, ag: int
) -> tuple[int, int]:
    """Re-orient a realized ``(hg, ag)`` (recorded as ``recorded_home`` at home) to the pick's home/away.

    If the recorded home team IS the pick's home team, the result stands; otherwise it is swapped. This is
    the orientation-correctness guarantee — the realized goals are aligned to the pick's home/away before
    ``points_for_match`` sees them.
    """
    if recorded_home == pick_home:
        return hg, ag
    if recorded_home == pick_away:
        return ag, hg
    raise UniverseScoringError(  # pragma: no cover - defensive; caller validates the pair membership
        f"Recorded home {recorded_home!r} matches neither pick side ({pick_home!r}, {pick_away!r})."
    )


def _match_points_for_entry(
    candidate: EntryCandidate,
    fixture_orientation: Mapping[str, tuple[str, str]],
    result_index: Mapping[frozenset[str], tuple[str, int, int]],
    rules: ScoringRules,
) -> float:
    """Sum match points over the candidate's scorelines, re-oriented to each pick's home/away."""
    phase = candidate.phase
    total = 0.0
    for match_id, (ph, pa) in candidate.scorelines.items():
        orient = fixture_orientation.get(match_id)
        if orient is None:
            raise UniverseScoringError(
                f"No fixture orientation for match_id {match_id!r}; cannot find its realized result."
            )
        pick_home, pick_away = orient
        rec = result_index.get(frozenset({pick_home, pick_away}))
        if rec is None:
            raise UniverseScoringError(
                f"Match {match_id!r} ({pick_home} v {pick_away}) has no realized result in the universe."
            )
        recorded_home, hg, ag = rec
        act_h, act_a = _oriented_result(pick_home, pick_away, recorded_home, hg, ag)
        total += rules.points_for_match(phase, ph, pa, act_h, act_a)
    return total


def _standings_points_for_entry(
    candidate: EntryCandidate,
    fixture_orientation: Mapping[str, tuple[str, str]],
    group_of_match: Mapping[str, str],
    group_teams: Mapping[str, tuple[str, ...]],
    universe: RichUniverse,
    rules: ScoringRules,
    tiebreakers: Sequence[str],
    *,
    fifa_rank: Mapping[str, int] | None = None,
) -> float:
    """Standings points = per_position × (#teams whose PREDICTED position == realized), capped per group.

    Builds our predicted table per group from our 6 picks (via the verified ``predicted_table`` chain) and
    awards ``standings_per_position`` for every team whose predicted finishing slot equals the universe's
    realized ``group_tables`` slot, capped at ``standings_max_per_group``. The standings coupling "falls
    out for free" — it is just our predicted order scored against the realized order.
    """
    per_pos = rules.standings_per_position.value
    cap = float(rules.standings_max_per_group)
    # Collect our picks per group as {(home_iso, away_iso): (hg, ag)}.
    outcome_by_group: dict[str, dict[tuple[str, str], tuple[int, int]]] = {}
    for match_id, pick in candidate.scorelines.items():
        group = group_of_match.get(match_id)
        if group is None:
            continue  # non-group match (KO not scored for standings); skip
        orient = fixture_orientation[match_id]
        outcome_by_group.setdefault(group, {})[orient] = pick

    total = 0.0
    for group, realized_order in universe.group_tables.items():
        outcome = outcome_by_group.get(group)
        if not outcome:
            continue
        if group not in group_teams:
            raise MissingGroupTeamsError(
                f"group_teams is missing scored group {group!r}; cannot build its predicted table "
                "(no silent team-list fallback)."
            )
        teams = list(group_teams[group])
        predicted = predicted_table(teams, outcome, tiebreakers, fifa_rank=fifa_rank)
        realized_pos = {team: pos for pos, team in enumerate(realized_order)}
        hits = sum(
            1 for pos, team in enumerate(predicted) if realized_pos.get(team) == pos
        )
        total += min(per_pos * hits, cap)
    return total


def _topscorer_points_for_entry(
    candidate: EntryCandidate,
    player_goals: Mapping[str, int],
    rules: ScoringRules,
) -> float:
    """Topscorer points = sum over picked topscorers of per_goal_points(phase, pos) × realized goals.

    Cited rule (scoring_rules.yaml topscorers.GROUP): every picked topscorer's goals across that team's 3
    group matches count, valued by the verified per-goal × positional multiplier (4:2:1 DEF/MID/ATT). A
    picked player absent from ``player_goals`` (e.g. a team that scored 0) contributes 0 — never an error.
    """
    total = 0.0
    for pick in candidate.topscorers:
        goals = int(player_goals.get(pick.player.player_id, 0))
        if goals == 0:
            continue
        per_goal = rules.per_goal_points(pick.phase, pick.player.position)
        total += per_goal * goals
    return total


def _champion_points_for_entry(
    candidate: EntryCandidate, universe: RichUniverse, rules: ScoringRules
) -> float:
    """``champion_bonus`` iff our champion pick's team key matches the realized champion, else 0.

    Matches on iso3, display, or martj42_name (the sim keys teams by display name; the contract carries
    all three) so the comparison is robust to which key the sim used.
    """
    team = candidate.champion.team
    keys = {team.iso3, team.display, team.martj42_name}
    return rules.champion_bonus.value if universe.champion in keys else 0.0


def score_entry_on_universe(
    entry: EntryCandidate,
    universe: RichUniverse,
    rules: ScoringRules,
    *,
    fixture_orientation: Mapping[str, tuple[str, str]],
    group_of_match: Mapping[str, str],
    group_teams: Mapping[str, tuple[str, ...]],
    player_goals: Mapping[str, int],
    tiebreakers: Sequence[str] | None = None,
    fifa_rank: Mapping[str, int] | None = None,
) -> float:
    """The Scorito total ``S(e, ω)`` for one ``RichUniverse``.

    ``entry`` is an :class:`EntryCandidate` (the decision variables). ``fixture_orientation[match_id] =
    (home_iso, away_iso)`` is the fixture's home/away orientation (the universe scorer re-orients realized
    results to it). ``group_of_match[match_id] = group_letter`` and ``group_teams[group] = (iso, ...)`` feed
    standings. ``player_goals[player_id]`` is the per-player realized goals for THIS universe (from
    :func:`player_goals_for_universe`). ``tiebreakers`` defaults to ``rules.standings_tiebreakers``.

    Total = match + standings + topscorer + champion, each from the verified kernels.
    """
    tb = tuple(tiebreakers) if tiebreakers is not None else tuple(rules.standings_tiebreakers)
    result_index = _result_index(universe.group_results)
    match_pts = _match_points_for_entry(entry, fixture_orientation, result_index, rules)
    standings_pts = _standings_points_for_entry(
        entry, fixture_orientation, group_of_match, group_teams, universe, rules, tb, fifa_rank=fifa_rank
    )
    topscorer_pts = _topscorer_points_for_entry(entry, player_goals, rules)
    champion_pts = _champion_points_for_entry(entry, universe, rules)
    return match_pts + standings_pts + topscorer_pts + champion_pts


def score_entry_over_sample(
    entry: EntryCandidate,
    universes: Sequence[RichUniverse],
    rules: ScoringRules,
    *,
    fixture_orientation: Mapping[str, tuple[str, str]],
    group_of_match: Mapping[str, str],
    group_teams: Mapping[str, tuple[str, ...]],
    team_shares: Mapping[str, Mapping[str, float]],
    seed: int,
    crn: bool = True,
    tiebreakers: Sequence[str] | None = None,
    fifa_rank: Mapping[str, int] | None = None,
    player_goals_cache: Sequence[Mapping[str, int]] | None = None,
) -> np.ndarray:
    """The score vector ``S_e ∈ ℝ^N`` over the N-universe CRN sample.

    Player goals are sampled per universe via :func:`player_goals_for_universe` (CRN: universe #k uses
    ``child_rng(seed + offset, k)``), or taken from ``player_goals_cache`` (precomputed once and reused
    across candidate entries — they do NOT depend on the entry, only the universe). Precomputing is the
    fast path the optimizer uses to keep candidate comparisons CRN-paired AND cheap.
    """
    if not universes:
        raise UniverseScoringError("score_entry_over_sample: empty universe sample.")
    tb = tuple(tiebreakers) if tiebreakers is not None else tuple(rules.standings_tiebreakers)
    scores = np.empty(len(universes), dtype=float)
    for k, u in enumerate(universes):
        if player_goals_cache is not None:
            pg = player_goals_cache[k]
        else:
            pg = player_goals_for_universe(u, k, team_shares, seed=seed, crn=crn)
        scores[k] = score_entry_on_universe(
            entry,
            u,
            rules,
            fixture_orientation=fixture_orientation,
            group_of_match=group_of_match,
            group_teams=group_teams,
            player_goals=pg,
            tiebreakers=tb,
            fifa_rank=fifa_rank,
        )
    return scores


def precompute_player_goals(
    universes: Sequence[RichUniverse],
    team_shares: Mapping[str, Mapping[str, float]],
    *,
    seed: int,
    crn: bool = True,
) -> list[dict[str, int]]:
    """Per-universe player-goal maps, computed ONCE (entry-independent) for CRN-paired reuse.

    Player goals depend only on the universe + the (fixed) scoring shares, not on the candidate entry, so
    they are sampled once and shared across every entry the optimizer compares — keeping comparisons both
    CRN-paired and cheap.
    """
    return [
        player_goals_for_universe(u, k, team_shares, seed=seed, crn=crn)
        for k, u in enumerate(universes)
    ]
