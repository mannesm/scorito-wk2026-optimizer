"""Shared fixtures for WP6 strategy tests — pure / offline.

Builds a synthetic 12-group x 6-match (72) GROUP fixture draw and matching ScorelinePick /
TopscorerPick / ChampionPick lists, plus the verified ScoringRules (from the repo YAML) and an
in-code one-provisional variant to exercise the gate.
"""

from __future__ import annotations

import string
from datetime import UTC, datetime

import pytest
from scorito_contracts import (
    ChampionPick,
    Confidence,
    FixtureDraw,
    GridSource,
    Match,
    Phase,
    Player,
    Position,
    ScoreGrid,
    ScorelinePick,
    ScoringRules,
    TeamRef,
    TopscorerPick,
    get_settings,
)
from scorito_contracts.scoring import MatchPhasePoints, RuleValue

GROUPS = list(string.ascii_uppercase[:12])  # A..L
TEAMS_PER_GROUP = 4
MATCHES_PER_GROUP = 6  # round-robin of 4 teams


# --------------------------------------------------------------------------- rules


@pytest.fixture(scope="session")
def verified_rules() -> ScoringRules:
    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


def _rv(value: float, source: Confidence = Confidence.VERIFIED) -> RuleValue:
    return RuleValue(value=value, source=source)


def make_rules(
    *,
    exact: float = 45.0,
    toto: float = 30.0,
    stack: float = 0.0,
    champion_source: Confidence = Confidence.VERIFIED,
    topscorer_count: float = 6.0,
) -> ScoringRules:
    """Minimal in-code GROUP rules; lets tests flip the champion_bonus provenance + counts."""
    match = {Phase.GROUP: MatchPhasePoints(exact=_rv(exact), toto=_rv(toto))}
    per_goal = {Phase.GROUP: {p: _rv(8.0) for p in Position}}
    return ScoringRules(
        match=match,
        exact_and_toto_stack=_rv(stack),
        standings_per_position=_rv(25.0),
        standings_max_per_group=100,
        topscorer_counts={Phase.GROUP: _rv(topscorer_count)},
        topscorer_per_goal=per_goal,
        scoring_goals_only=_rv(1.0),
        champion_bonus=_rv(250.0, champion_source),
    )


@pytest.fixture
def rules() -> ScoringRules:
    return make_rules()


# --------------------------------------------------------------------------- teams / fixtures


def team(iso3: str) -> TeamRef:
    return TeamRef(iso3=iso3, display=f"Team {iso3}", martj42_name=iso3)


def _round_robin_pairs(n: int = 4) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def build_draw() -> FixtureDraw:
    """A synthetic 12-group, 4-team, round-robin GROUP draw (72 matches)."""
    matches: list[Match] = []
    groups: dict[str, tuple[TeamRef, ...]] = {}
    base = datetime(2026, 6, 12, 12, 0, tzinfo=UTC)
    for gi, g in enumerate(GROUPS):
        teams = [team(f"{g}{k}") for k in range(TEAMS_PER_GROUP)]
        groups[g] = tuple(teams)
        for mi, (i, j) in enumerate(_round_robin_pairs(TEAMS_PER_GROUP)):
            matches.append(
                Match(
                    match_id=f"G{g}M{mi}",
                    phase=Phase.GROUP,
                    group=g,
                    home=teams[i],
                    away=teams[j],
                    kickoff_utc=base.replace(hour=12 + (gi * MATCHES_PER_GROUP + mi) % 12),
                    neutral=True,
                )
            )
    return FixtureDraw(matches=tuple(matches), groups=groups)


@pytest.fixture(scope="session")
def draw() -> FixtureDraw:
    return build_draw()


# --------------------------------------------------------------------------- picks


def build_scorelines(draw: FixtureDraw) -> list[ScorelinePick]:
    """One deterministic ScorelinePick per match, varied scores + EVs + top_alternatives."""
    picks: list[ScorelinePick] = []
    for idx, m in enumerate(draw.matches):
        h = idx % 3
        a = (idx + 1) % 2
        ev = 20.0 + (idx % 7)
        picks.append(
            ScorelinePick(
                match_id=m.match_id,
                home_goals=h,
                away_goals=a,
                expected_points=ev,
                grid_source=GridSource.MARKET,
                top_alternatives=((h + 1, a, ev - 2.0), (h, a + 1, ev - 5.0)),
            )
        )
    return picks


@pytest.fixture
def scorelines(draw: FixtureDraw) -> list[ScorelinePick]:
    return build_scorelines(draw)


def player(pid: str, iso3: str, pos: Position) -> Player:
    return Player(player_id=pid, display=f"Player {pid}", team=team(iso3), position=pos)


def build_topscorers(n: int = 6) -> list[TopscorerPick]:
    positions = [Position.ATT, Position.MID, Position.DEF, Position.ATT, Position.MID, Position.GK]
    out: list[TopscorerPick] = []
    for i in range(n):
        pos = positions[i % len(positions)]
        out.append(
            TopscorerPick(
                phase=Phase.GROUP,
                player=player(f"P{i}", GROUPS[i % len(GROUPS)] + "0", pos),
                expected_goals=1.5 - 0.1 * i,
                expected_points=40.0 - 3.0 * i,
            )
        )
    return out


@pytest.fixture
def topscorers() -> list[TopscorerPick]:
    return build_topscorers(6)


def build_champion(iso3: str = "A0", p: float = 0.18, ev: float = 45.0) -> ChampionPick:
    return ChampionPick(
        team=team(iso3),
        p_champion=p,
        expected_points=ev,
        ownership_estimate=None,
    )


@pytest.fixture
def champion() -> ChampionPick:
    return build_champion()


# --------------------------------------------------------------------------- grids (for sanity)


def build_grids(draw: FixtureDraw, picks: list[ScorelinePick]) -> list[ScoreGrid]:
    """Grids whose modal cell differs from some picks (so 'where we differ from chalk' is non-trivial)."""
    grids: list[ScoreGrid] = []
    pick_by_id = {p.match_id: p for p in picks}
    for idx, m in enumerate(draw.matches):
        # Make the modal cell 1-0 for even idx, 0-0 for odd idx.
        if idx % 2 == 0:
            matrix = ((0.30, 0.20), (0.40, 0.10))  # arg-max = (1,0)
        else:
            matrix = ((0.45, 0.20), (0.25, 0.10))  # arg-max = (0,0)
        grids.append(
            ScoreGrid(
                match_id=m.match_id,
                max_goals=1,
                matrix=matrix,
                source=pick_by_id[m.match_id].grid_source,
            )
        )
    return grids


@pytest.fixture
def grids(draw: FixtureDraw, scorelines: list[ScorelinePick]) -> list[ScoreGrid]:
    return build_grids(draw, scorelines)
