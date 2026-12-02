"""The strength-draw Monte-Carlo of the full WC2026 bracket.

Per simulation (the R4 methodology):
  1.  draw each team's latent strength ONCE (a per-team form offset around its point estimate),
  2.  simulate all 72 group matches from those drawn strengths,
  3.  rank each group with the VERIFIED tiebreaker chain (re-implemented here from
      ``ScoringRules.standings_tiebreakers`` — H2H first; no dependency on scorito_match_model),
  4.  pick the 8 best third-placed teams (points, GD, goals, then a FIFA-rank fallback),
  5.  slot winners/runners-up/thirds into the R32 via the config Annex-C mapping, then play the
      single-elimination tree R32 -> R16 -> QF -> SF -> Final, resolving drawn KO ties by coin flip,
  6.  record, per team, the furthest phase reached + final group rank.

Because the strength is drawn once and reused across every match, cross-match outcomes are coherent
(a strong draw both wins the group AND runs deep). Common Random Numbers: simulation ``k`` is driven
by a child RNG spawned deterministically from ``(seed, k)`` via ``SeedSequence.spawn``, so any caller
can reproduce "universe #k" and compare candidate entries on identical sampled tournaments.
"""

from __future__ import annotations

import secrets
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict
from scorito_contracts import Phase

from .errors import SimulationError, TournamentConfigError
from .format_2026 import (
    GROUP_LETTERS,
    GROUP_SIZE,
    KO_PHASES,
    N_BEST_THIRDS,
    TournamentFormat,
)
from .strengths import (
    TeamStrength,
    draw_perturbed_attacks_defences,
    expected_goals,
    sample_scoreline,
)

# Verified tiebreaker tokens (config/scoring_rules.yaml standings.tiebreakers).
TB_H2H_POINTS = "h2h_points"
TB_H2H_GD = "h2h_goal_difference"
TB_H2H_GOALS = "h2h_goals_scored"
TB_REAPPLY_H2H = "reapply_h2h_among_still_tied"
TB_OVERALL_GD = "overall_goal_difference"
TB_OVERALL_GOALS = "overall_goals_scored"
TB_FIFA = "fifa_ranking"

_WIN, _DRAW = 3, 1


class SimUniverse(BaseModel):
    """One simulated tournament (for CRN sharing with WP6/WP7).

    ``reached[team]`` = the furthest Phase the team played in (GROUP if eliminated in the group
    stage; FINAL if it played the final). ``champion`` = the tournament winner. ``group_rank[team]``
    = final group position (1..4).
    """

    model_config = ConfigDict(frozen=True)

    champion: str
    reached: dict[str, Phase]
    group_rank: dict[str, int]


class RichUniverse(BaseModel):
    """One simulated tournament with the realized DETAIL the joint optimizer (WP9 / ADR-0012) needs.

    A :class:`SimUniverse` keeps only champion / furthest-phase / group-rank — enough to aggregate
    P(champion) and P(reach phase), but NOT enough to score an *entry* (which needs the realized group
    scorelines, the realized final tables, and per-team goals). ``RichUniverse`` carries those, sampled
    on the SAME CRN stream as :class:`SimUniverse` (it is the single source of truth — ``simulate_one``
    derives the lean ``SimUniverse`` from it, so the two never drift and reproduce identically).

    Fields are intentionally PLAIN containers (tuples/dicts of primitives), not nested pydantic models,
    so building ~20k of these per forecast stays cheap.

    * ``group_results`` : every group match AS PLAYED — ``(home, away, home_goals, away_goals, group)``;
      ``home``/``away`` are the orientation the sim used (host teams are oriented home in their home
      group, everything else neutral). The universe scorer matches a fixture pick to its result by the
      unordered team-name pair and re-orients to the fixture's home/away.
    * ``group_tables`` : group letter -> the realized finishing order (1st..4th), for standings scoring.
    * ``group_goals``  : team -> goals SCORED across its 3 group matches (the group-phase topscorer
      attribution input; player goals are drawn from these shares downstream, never here).

    KO-stage per-match scores are deliberately NOT recorded yet (the group entry only needs the group
    detail + the champion); a KO extension is future work flagged in ADR-0012.
    """

    model_config = ConfigDict(frozen=True)

    champion: str
    reached: dict[str, Phase]
    group_rank: dict[str, int]
    group_tables: dict[str, tuple[str, ...]]
    group_results: tuple[tuple[str, str, int, int, str], ...]
    group_goals: dict[str, int]

    def to_sim_universe(self) -> SimUniverse:
        """The lean view (champion / reached / group_rank) consumed by the aggregate forecast."""
        return SimUniverse(
            champion=self.champion, reached=self.reached, group_rank=self.group_rank
        )


# Furthest-phase ordering: GROUP < R32 < R16 < QF < SF < FINAL. A team that "reached" FINAL also
# reached every earlier KO phase (used when aggregating P(reach phase)).
_PHASE_ORDER: tuple[Phase, ...] = (Phase.GROUP, *KO_PHASES)
_PHASE_RANK: dict[Phase, int] = {p: i for i, p in enumerate(_PHASE_ORDER)}


def _team_table_key(
    team: str,
    tied: list[str],
    results: dict[tuple[str, str], tuple[int, int]],
    table: dict[str, dict[str, int]],
    tiebreakers: Sequence[str],
    fifa_rank: Mapping[str, int] | None,
) -> tuple[float, ...]:
    """Descending sort key for ``team`` among ``tied``, per the verified tiebreaker chain.

    ``results[(home, away)] = (home_goals, away_goals)`` for the matches played in the group.
    Overall points are always the primary key (handled by the caller grouping by points first); the
    tokens here resolve teams already level on points. ``reapply_h2h_among_still_tied`` re-emits the
    H2H triple computed over the currently-tied subset.
    """
    h2h = _h2h_stats(tied, results)
    key: list[float] = []
    for tb in tiebreakers:
        if tb == TB_H2H_POINTS:
            key.append(float(h2h[team]["points"]))
        elif tb == TB_H2H_GD:
            key.append(float(h2h[team]["gd"]))
        elif tb == TB_H2H_GOALS:
            key.append(float(h2h[team]["gf"]))
        elif tb == TB_REAPPLY_H2H:
            key.extend([float(h2h[team]["points"]), float(h2h[team]["gd"]), float(h2h[team]["gf"])])
        elif tb == TB_OVERALL_GD:
            key.append(float(table[team]["gd"]))
        elif tb == TB_OVERALL_GOALS:
            key.append(float(table[team]["gf"]))
        elif tb == TB_FIFA:
            r = fifa_rank.get(team) if fifa_rank else None
            key.append(-float(r) if r is not None else 0.0)
        else:
            raise TournamentConfigError(f"Unknown tiebreaker token: {tb!r}")
    return tuple(key)


def _compute_table(
    teams: list[str], results: dict[tuple[str, str], tuple[int, int]]
) -> dict[str, dict[str, int]]:
    table = {t: {"points": 0, "gf": 0, "ga": 0, "gd": 0} for t in teams}
    for (home, away), (hg, ag) in results.items():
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
    tied: list[str], results: dict[tuple[str, str], tuple[int, int]]
) -> dict[str, dict[str, int]]:
    sub = {t: {"points": 0, "gf": 0, "ga": 0, "gd": 0} for t in tied}
    tied_set = set(tied)
    for (home, away), (hg, ag) in results.items():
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


def rank_group(
    teams: list[str],
    results: dict[tuple[str, str], tuple[int, int]],
    tiebreakers: Sequence[str],
    fifa_rank: Mapping[str, int] | None,
    rng: np.random.Generator,
) -> list[str]:
    """Return ``teams`` ordered 1st..4th by the verified chain; ties past the chain broken by lot.

    Groups by overall points first (the always-primary key), then resolves each points-tied block via
    :func:`_team_table_key`. Any teams still identical after the full chain are ordered by a seeded
    coin-toss (drawing of lots) so the result is deterministic given the RNG.
    """
    table = _compute_table(teams, results)
    by_points: dict[int, list[str]] = {}
    for t in teams:
        by_points.setdefault(table[t]["points"], []).append(t)

    ordered: list[str] = []
    for pts in sorted(by_points, reverse=True):
        block = by_points[pts]
        if len(block) == 1:
            ordered.extend(block)
            continue
        keyed = {t: _team_table_key(t, block, results, table, tiebreakers, fifa_rank) for t in block}
        # group by identical key
        groups_by_key: dict[tuple[float, ...], list[str]] = {}
        for t in block:
            groups_by_key.setdefault(keyed[t], []).append(t)
        for k in sorted(groups_by_key, reverse=True):
            still_tied = groups_by_key[k]
            if len(still_tied) > 1:
                # drawing of lots: seeded permutation (deterministic given rng)
                perm = rng.permutation(len(still_tied))
                still_tied = [still_tied[i] for i in perm]
            ordered.extend(still_tied)
    if len(ordered) != len(teams):  # pragma: no cover - defensive
        raise SimulationError("Group ranking dropped or duplicated a team.")
    return ordered


def rank_best_thirds(
    thirds: dict[str, dict[str, int]],
    fifa_rank: Mapping[str, int] | None,
    rng: np.random.Generator,
) -> list[str]:
    """Rank the 12 third-placed teams; return them best->worst (caller takes top 8).

    Keys: overall points, then goal difference, then goals scored, then FIFA-rank fallback (lower
    number better), then a seeded drawing of lots. ``thirds[team] = {"points","gd","gf"}``.
    """
    def key(team: str) -> tuple[float, float, float, float]:
        r = fifa_rank.get(team) if fifa_rank else None
        return (
            float(thirds[team]["points"]),
            float(thirds[team]["gd"]),
            float(thirds[team]["gf"]),
            -float(r) if r is not None else 0.0,
        )

    teams = list(thirds)
    # group by identical key, break residual ties by lot
    by_key: dict[tuple[float, float, float, float], list[str]] = {}
    for t in teams:
        by_key.setdefault(key(t), []).append(t)
    ordered: list[str] = []
    for k in sorted(by_key, reverse=True):
        block = by_key[k]
        if len(block) > 1:
            perm = rng.permutation(len(block))
            block = [block[i] for i in perm]
        ordered.extend(block)
    return ordered


def _play_ko_match(
    home: str,
    away: str,
    attack: Mapping[str, float],
    defence: Mapping[str, float],
    rng: np.random.Generator,
    *,
    rho: float,
) -> str:
    """Play a single KO tie (neutral) and return the winner. Drawn ties resolved by coin flip."""
    lam_h, lam_a = expected_goals(home, away, attack, defence, neutral=True)
    hg, ag = sample_scoreline(lam_h, lam_a, rng, rho=rho)
    if hg > ag:
        return home
    if ag > hg:
        return away
    # extra-time / penalties: unbiased coin flip (LOCKED default).
    return home if rng.random() < 0.5 else away


def simulate_one(
    fmt: TournamentFormat,
    strengths: Mapping[str, TeamStrength],
    tiebreakers: Sequence[str],
    rng: np.random.Generator,
    *,
    fifa_rank: Mapping[str, int] | None = None,
    rho: float = 0.0,
) -> SimUniverse:
    """Run ONE full tournament from a single strength draw. Returns a :class:`SimUniverse`.

    Thin wrapper over :func:`simulate_one_rich` (the single source of truth) — so the lean and rich
    views are always produced by the IDENTICAL RNG sequence and can never drift. The marginal cost of
    recording the rich detail is a few dict/tuple builds per match (no extra RNG draws), negligible on
    the aggregate-forecast hot path.
    """
    return simulate_one_rich(
        fmt, strengths, tiebreakers, rng, fifa_rank=fifa_rank, rho=rho
    ).to_sim_universe()


def simulate_one_rich(
    fmt: TournamentFormat,
    strengths: Mapping[str, TeamStrength],
    tiebreakers: Sequence[str],
    rng: np.random.Generator,
    *,
    fifa_rank: Mapping[str, int] | None = None,
    rho: float = 0.0,
) -> RichUniverse:
    """Run ONE full tournament from a single strength draw, recording the realized detail.

    Identical simulation logic + RNG order as the (former) ``simulate_one``; additionally records every
    group scoreline as played, each group's realized finishing order, and per-team group-stage goals
    (see :class:`RichUniverse`). The recording consumes NO randomness, so any caller comparing this to
    :func:`simulate_one` on the same ``(seed, sim_index)`` gets a bit-identical champion / reached /
    group_rank (a test pins this CRN equivalence).
    """
    teams = list(fmt.all_teams())
    attack, defence = draw_perturbed_attacks_defences(teams, strengths, rng)

    reached: dict[str, Phase] = {t: Phase.GROUP for t in teams}
    group_rank: dict[str, int] = {}
    winners: dict[str, str] = {}  # "1A" -> team
    runners: dict[str, str] = {}  # "2A" -> team
    thirds_stats: dict[str, dict[str, int]] = {}
    third_of_group: dict[str, str] = {}  # team -> group letter (for slotting)

    # Rich recording (no RNG consumed): realized scorelines, tables, and group-stage goals.
    group_results_acc: list[tuple[str, str, int, int, str]] = []
    group_tables_acc: dict[str, tuple[str, ...]] = {}
    group_goals_acc: dict[str, int] = {t: 0 for t in teams}

    # --- group stage ---
    for letter in GROUP_LETTERS:
        gteams = list(fmt.groups[letter])
        results: dict[tuple[str, str], tuple[int, int]] = {}
        for i in range(GROUP_SIZE):
            for j in range(i + 1, GROUP_SIZE):
                home, away = gteams[i], gteams[j]
                # host home games are non-neutral; orient so the host is "home".
                host_home = fmt.is_host(home) and fmt.hosts.get(home) == letter
                host_away = fmt.is_host(away) and fmt.hosts.get(away) == letter
                if host_away and not host_home:
                    home, away = away, home
                    host_home = True
                neutral = not host_home
                lam_h, lam_a = expected_goals(
                    home, away, attack, defence, home_is_host=host_home, neutral=neutral
                )
                results[(home, away)] = sample_scoreline(lam_h, lam_a, rng, rho=rho)
        order = rank_group(gteams, results, tiebreakers, fifa_rank, rng)
        for pos, t in enumerate(order, start=1):
            group_rank[t] = pos
        winners[f"1{letter}"] = order[0]
        runners[f"2{letter}"] = order[1]
        third = order[2]
        third_of_group[third] = letter
        tbl = _compute_table(gteams, results)
        thirds_stats[third] = {
            "points": tbl[third]["points"],
            "gd": tbl[third]["gd"],
            "gf": tbl[third]["gf"],
        }
        # record realized detail for this group (orientation = as played above)
        for (h_name, a_name), (hg, ag) in results.items():
            group_results_acc.append((h_name, a_name, hg, ag, letter))
            group_goals_acc[h_name] = group_goals_acc.get(h_name, 0) + hg
            group_goals_acc[a_name] = group_goals_acc.get(a_name, 0) + ag
        group_tables_acc[letter] = tuple(order)

    # --- best 8 thirds ---
    ranked_thirds = rank_best_thirds(thirds_stats, fifa_rank, rng)
    qualifying_thirds = ranked_thirds[:N_BEST_THIRDS]
    qualifying_letters = [third_of_group[t] for t in qualifying_thirds]
    # Pass the R32 opponent-group map so a third is never slotted against its OWN group's team
    # (FIFA Annex-C guarantees this; our default slotter enforces it; the table path is validated).
    slot_to_letter = fmt.thirds_slotting.assign(
        qualifying_letters, fmt.third_slot_opponent_group()
    )
    letter_to_third_team = {third_of_group[t]: t for t in qualifying_thirds}
    team_group = fmt.team_to_group()

    # resolve R32 slot templates -> concrete teams
    def resolve_slot(slot: str) -> str:
        if slot.startswith("1"):
            return winners[slot]
        if slot.startswith("2"):
            return runners[slot]
        if slot.startswith("3W"):
            letter = slot_to_letter[slot]
            return letter_to_third_team[letter]
        raise TournamentConfigError(f"Unknown R32 slot template {slot!r}.")  # pragma: no cover

    # everyone who qualified to R32 "reached" R32
    bracket: list[str] = []
    for a, b in fmt.r32_slots:
        ta, tb = resolve_slot(a), resolve_slot(b)
        if ta == tb:  # pragma: no cover - defensive
            raise SimulationError(f"R32 match resolves to the same team twice: {ta}")
        # Defense-in-depth: an illegal same-GROUP R32 pairing must never build silently.
        if team_group[ta] == team_group[tb]:
            raise TournamentConfigError(
                f"R32 match ({a}->{ta}, {b}->{tb}) pairs two teams from group "
                f"{team_group[ta]}; check Annex-C slotting / r32_slots."
            )
        bracket.extend([ta, tb])
    for t in bracket:
        if _PHASE_RANK[Phase.R32] > _PHASE_RANK[reached[t]]:
            reached[t] = Phase.R32

    # --- knockout tree ---
    # current[k] holds the team in bracket-position k; matches pair (2k, 2k+1).
    current = list(bracket)  # 32 entries
    for phase in KO_PHASES:
        if len(current) == 1:
            break  # FINAL already produced a single winner below
        next_round: list[str] = []
        for k in range(0, len(current), 2):
            home, away = current[k], current[k + 1]
            w = _play_ko_match(home, away, attack, defence, rng, rho=rho)
            next_round.append(w)
        # winners of this phase reach the NEXT phase (or are champion after the FINAL).
        nxt_index = _PHASE_RANK[phase] + 1
        if nxt_index < len(_PHASE_ORDER):
            nxt_phase = _PHASE_ORDER[nxt_index]
            for w in next_round:
                if _PHASE_RANK[nxt_phase] > _PHASE_RANK[reached[w]]:
                    reached[w] = nxt_phase
        current = next_round

    if len(current) != 1:  # pragma: no cover - defensive
        raise SimulationError(f"Knockout tree did not resolve to one champion; got {len(current)}.")
    champion = current[0]

    return RichUniverse(
        champion=champion,
        reached=reached,
        group_rank=group_rank,
        group_tables=group_tables_acc,
        group_results=tuple(group_results_acc),
        group_goals=group_goals_acc,
    )


def child_rng(seed: int, sim_index: int, crn: bool) -> np.random.Generator:
    """Deterministic per-simulation RNG.

    With ``crn=True`` simulation ``k`` is driven by ``SeedSequence(seed).spawn(...)[k]`` so any caller
    can reproduce "universe #k" and compare candidate entries on identical sampled tournaments. With
    ``crn=False`` each call mixes in a fresh entropy term so paired comparisons see independent
    streams (the baseline against which CRN variance-reduction is demonstrated).
    """
    if crn:
        ss = np.random.SeedSequence(seed)
        child = ss.spawn(sim_index + 1)[sim_index]
        return np.random.default_rng(child)
    # non-CRN: mix in a fresh OS-entropy integer so paired comparisons see independent streams.
    fresh = int.from_bytes(secrets.token_bytes(8), "big")
    ss = np.random.SeedSequence([seed, sim_index, fresh])
    return np.random.default_rng(ss)
