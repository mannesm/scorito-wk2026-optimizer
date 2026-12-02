"""Shared fixtures for WP9 jointopt tests — fully offline + deterministic.

Builds a SMALL synthetic tournament that the real ``MonteCarloTournament.simulate_rich`` runs, plus a
matching ``FixtureDraw`` whose ``TeamRef.iso3`` equals the sim's team key (the sim keys teams by their group
name, e.g. "A1"), so the universe scorer's orientation / standings / champion lookups line up with the
realized universes. Grids, an EV warm-start ``EntryCandidate``, per-team scoring shares, and the verified
``ScoringRules`` round it out.

No ``tests/__init__.py``; helpers are exposed via fixtures (no ``from tests.conftest import``).
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
from scorito_contracts import (
    ChampionPick,
    FixtureDraw,
    GridSource,
    Match,
    Phase,
    Player,
    Position,
    ScoreGrid,
    ScoringRules,
    TeamRef,
    TopscorerPick,
    get_settings,
)
from scorito_jointopt import EntryCandidate, build_team_shares
from scorito_tournament import MonteCarloTournament, RichUniverse, TeamStrength
from scorito_tournament.format_2026 import GROUP_LETTERS, GROUP_SIZE
from scorito_tournament.simulate import child_rng, simulate_one_rich

VERIFIED_TIEBREAKERS: tuple[str, ...] = (
    "h2h_points",
    "h2h_goal_difference",
    "h2h_goals_scored",
    "reapply_h2h_among_still_tied",
    "overall_goal_difference",
    "overall_goals_scored",
    "fifa_ranking",
)

SEED = 20260611
N_SIMS = 600


# --------------------------------------------------------------------------- rules


@pytest.fixture(scope="session")
def rules() -> ScoringRules:
    """The repo's VERIFIED ScoringRules (single source of truth for the objective)."""
    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


@pytest.fixture(scope="session")
def tiebreakers() -> tuple[str, ...]:
    return VERIFIED_TIEBREAKERS


# --------------------------------------------------------------------------- format + strengths


def _team_names() -> list[str]:
    return [f"{letter}{i}" for letter in GROUP_LETTERS for i in range(1, GROUP_SIZE + 1)]


@pytest.fixture(scope="session")
def fmt():
    from scorito_tournament.format_2026 import (
        GROUP_LETTERS as GL,
    )
    from scorito_tournament.format_2026 import (
        ThirdsSlotting,
        TournamentFormat,
        _default_r32_slots,
    )

    groups = {letter: tuple(f"{letter}{i}" for i in range(1, GROUP_SIZE + 1)) for letter in GL}
    return TournamentFormat(
        groups=groups,
        hosts={},
        deadline_utc="2026-06-11T19:00:00+00:00",
        r32_slots=_default_r32_slots(),
        thirds_slotting=ThirdsSlotting(
            slot_group_letters=tuple(GL[:8]), table={}, provisional=True
        ),
    )


@pytest.fixture(scope="session")
def strengths(fmt) -> dict[str, TeamStrength]:
    """Graded strengths: a clear favourite ('A1') so the champion distribution is non-uniform."""
    teams = list(fmt.all_teams())
    out: dict[str, TeamStrength] = {t: TeamStrength.from_rating(0.0, sigma=0.18) for t in teams}
    out["A1"] = TeamStrength.from_rating(2.0, sigma=0.18)
    out["B1"] = TeamStrength.from_rating(1.2, sigma=0.18)
    return out


@pytest.fixture(scope="session")
def universes(fmt, strengths, tiebreakers) -> list[RichUniverse]:
    """N CRN rich universes from the real simulator (rho = -0.13, the project's fixed global rho)."""
    mc = MonteCarloTournament(fmt, tiebreakers, rho=-0.13)
    return list(mc.simulate_rich(strengths, n_sims=N_SIMS, seed=SEED, crn=True))


# --------------------------------------------------------------------------- fixture draw (matches the sim)


def _team_ref(name: str) -> TeamRef:
    # iso3 == the sim team key so the universe scorer lines up with the realized universes.
    return TeamRef(iso3=name, display=name, martj42_name=name)


@pytest.fixture(scope="session")
def draw(fmt) -> FixtureDraw:
    """A GROUP FixtureDraw whose orientation matches the sim's group round-robin (i<j home)."""
    matches: list[Match] = []
    groups: dict[str, tuple[TeamRef, ...]] = {}
    base = datetime(2026, 6, 12, 12, 0, tzinfo=UTC)
    for gi, letter in enumerate(GROUP_LETTERS):
        gteams = list(fmt.groups[letter])
        groups[letter] = tuple(_team_ref(t) for t in gteams)
        mi = 0
        for i in range(GROUP_SIZE):
            for j in range(i + 1, GROUP_SIZE):
                matches.append(
                    Match(
                        match_id=f"G{letter}M{mi}",
                        phase=Phase.GROUP,
                        group=letter,
                        home=_team_ref(gteams[i]),
                        away=_team_ref(gteams[j]),
                        kickoff_utc=base.replace(hour=12 + (gi + mi) % 12),
                        neutral=True,
                    )
                )
                mi += 1
    return FixtureDraw(matches=tuple(matches), groups=groups)


# --------------------------------------------------------------------------- grids


def _grid_for(match_id: str, lam_h: float, lam_a: float) -> ScoreGrid:
    """A small 4x4 independent-Poisson grid (normalized) — the de-vigged market proxy for tests."""
    max_g = 3
    cells = np.zeros((max_g + 1, max_g + 1))
    for h in range(max_g + 1):
        for a in range(max_g + 1):
            cells[h, a] = _pois(h, lam_h) * _pois(a, lam_a)
    cells = cells / cells.sum()
    matrix = tuple(tuple(float(x) for x in row) for row in cells)
    return ScoreGrid(match_id=match_id, max_goals=max_g, matrix=matrix, source=GridSource.MARKET)


def _pois(k: int, lam: float) -> float:
    from math import exp, factorial

    return exp(-lam) * lam**k / factorial(k)


@pytest.fixture(scope="session")
def grids(draw) -> list[ScoreGrid]:
    """One grid per group match; the favourite's home matches lean higher-scoring for it."""
    out: list[ScoreGrid] = []
    for m in draw.matches:
        lam_h, lam_a = 1.3, 1.3
        if m.home.iso3 in ("A1", "B1"):
            lam_h, lam_a = 1.9, 0.9
        elif m.away.iso3 in ("A1", "B1"):
            lam_h, lam_a = 0.9, 1.9
        out.append(_grid_for(m.match_id, lam_h, lam_a))
    return out


# --------------------------------------------------------------------------- players / scoring shares


@pytest.fixture(scope="session")
def players_by_team(fmt) -> dict[str, list[str]]:
    """Two players per team: '<team>_p1' (ATT, high share) and '<team>_p2' (MID, low share)."""
    out: dict[str, list[str]] = {}
    for t in fmt.all_teams():
        out[t] = [f"{t}_p1", f"{t}_p2"]
    return out


@pytest.fixture(scope="session")
def e_goals_shares(players_by_team) -> dict[str, float]:
    """E[goals] weights: p1 carries 0.7 of the team's goals, p2 0.3 (un-normalized is fine)."""
    out: dict[str, float] = {}
    for _team, players in players_by_team.items():
        out[players[0]] = 0.7
        out[players[1]] = 0.3
    return out


@pytest.fixture(scope="session")
def team_shares(e_goals_shares, players_by_team) -> dict[str, dict[str, float]]:
    return build_team_shares(e_goals_shares, players_by_team)


def _player(pid: str, team: str, pos: Position) -> Player:
    return Player(player_id=pid, display=pid, team=_team_ref(team), position=pos)


# --------------------------------------------------------------------------- the EV warm-start entry


def _ev_picks(grids: list[ScoreGrid], rules: ScoringRules) -> dict[str, tuple[int, int]]:
    from scorito_scorelines import expected_points, rank_surface

    picks: dict[str, tuple[int, int]] = {}
    for g in grids:
        surface = expected_points(g, Phase.GROUP, rules)
        ranked = rank_surface(surface)
        h, a, _ev = ranked[0]
        picks[g.match_id] = (h, a)
    return picks


@pytest.fixture(scope="session")
def ev_entry(grids, rules, players_by_team) -> EntryCandidate:
    """The EV warm start: per-match argmax scorelines + a 6-topscorer slate + the favourite champion."""
    scorelines = _ev_picks(grids, rules)
    # 6 group topscorers: the favourite teams' p1 (ATT) players (a defensible EV-ish slate).
    fav_teams = ["A1", "B1", "A2", "B2", "C1", "D1"]
    topscorers = tuple(
        TopscorerPick(
            phase=Phase.GROUP,
            player=_player(players_by_team[t][0], t, Position.ATT),
            expected_goals=1.0,
            expected_points=8.0,
        )
        for t in fav_teams
    )
    champion = ChampionPick(
        team=_team_ref("A1"), p_champion=0.2, expected_points=50.0, ownership_estimate=None
    )
    return EntryCandidate(
        phase=Phase.GROUP, scorelines=scorelines, topscorers=topscorers, champion=champion
    )


@pytest.fixture(scope="session")
def champion_probs(strengths) -> dict[str, float]:
    """A de-vigged-style champion futures map (favourite A1, then B1, the rest small)."""
    teams = list(strengths)
    base = {t: 1.0 for t in teams}
    base["A1"] = 18.0
    base["B1"] = 9.0
    total = sum(base.values())
    return {t: base[t] / total for t in teams}


@pytest.fixture(scope="session")
def topscorer_e_goals(players_by_team) -> dict[str, float]:
    """Topscorer E[goals] for the field's topscorer draws: A1/B1 strikers lead the herd."""
    out: dict[str, float] = {}
    for team, players in players_by_team.items():
        lead = 2.5 if team in ("A1", "B1") else 1.0
        out[players[0]] = lead
        out[players[1]] = lead * 0.4
    return out


# --------------------------------------------------------------------------- helpers exposed to tests


@pytest.fixture
def make_player():
    return _player


@pytest.fixture
def make_team_ref():
    return _team_ref


@pytest.fixture
def simulate_one_rich_fn():
    return simulate_one_rich


@pytest.fixture
def child_rng_fn():
    return child_rng
