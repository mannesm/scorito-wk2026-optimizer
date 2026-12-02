"""Shared fixtures: synthetic ScoreGrids, the verified ScoringRules, and rule variants.

Pure / offline. Grids are hand-built or Poisson-derived numpy; rules load from the repo's verified
``config/scoring_rules.yaml`` (and config-only variants for the rule-agnostic tests).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest
from scorito_contracts import (
    Confidence,
    GridSource,
    GroupStandingProbs,
    Match,
    Phase,
    ScoreGrid,
    ScoringRules,
    TeamRef,
    get_settings,
)
from scorito_contracts.scoring import MatchPhasePoints, RuleValue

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
    closeness: float | None = None,
    exact_source: Confidence = Confidence.VERIFIED,
    standings_per_position: float = 25.0,
    tiebreakers: tuple[str, ...] = (
        "h2h_points",
        "h2h_goal_difference",
        "h2h_goals_scored",
        "reapply_h2h_among_still_tied",
        "overall_goal_difference",
        "overall_goals_scored",
        "fifa_ranking",
    ),
) -> ScoringRules:
    """A minimal rules object built in-code (lets tests flip stack/closeness/scale freely)."""
    from scorito_contracts import Position

    match = {
        Phase.GROUP: MatchPhasePoints(exact=_rv(exact, exact_source), toto=_rv(toto)),
    }
    per_goal = {Phase.GROUP: {p: _rv(8.0) for p in Position}}
    return ScoringRules(
        match=match,
        exact_and_toto_stack=_rv(stack),
        closeness_tier=(_rv(closeness) if closeness is not None else None),
        standings_per_position=_rv(standings_per_position),
        standings_max_per_group=100,
        standings_tiebreakers=tiebreakers,
        topscorer_counts={Phase.GROUP: _rv(6.0)},
        topscorer_per_goal=per_goal,
        scoring_goals_only=_rv(1.0),
        champion_bonus=_rv(250.0),
    )


@pytest.fixture
def rules() -> ScoringRules:
    return make_rules()


# --------------------------------------------------------------------------- grids


def grid_from_matrix(
    match_id: str,
    matrix: list[list[float]],
    *,
    source: GridSource = GridSource.MARKET,
) -> ScoreGrid:
    rows = tuple(tuple(float(x) for x in row) for row in matrix)
    return ScoreGrid(
        match_id=match_id,
        max_goals=len(rows) - 1,
        matrix=rows,
        source=source,
    )


def poisson_grid(
    match_id: str,
    lam_home: float,
    lam_away: float,
    *,
    max_goals: int = 8,
    source: GridSource = GridSource.MARKET,
) -> ScoreGrid:
    """Independent-Poisson grid (truncated + renormalized). Enough for EV/coupling tests."""
    h = np.array([math.exp(-lam_home) * lam_home**k / math.factorial(k) for k in range(max_goals + 1)])
    a = np.array([math.exp(-lam_away) * lam_away**k / math.factorial(k) for k in range(max_goals + 1)])
    m = np.outer(h, a)
    m = m / m.sum()
    return grid_from_matrix(match_id, m.tolist(), source=source)


@pytest.fixture
def favorite_low_total_grid() -> ScoreGrid:
    """Strong home favorite, low total: EV pick should be a low decisive score (e.g. 1-0)."""
    return poisson_grid("FAV", lam_home=1.25, lam_away=0.45, max_goals=8)


# --------------------------------------------------------------------------- teams / fixtures


def team(iso3: str) -> TeamRef:
    return TeamRef(iso3=iso3, display=iso3, martj42_name=iso3)


def make_match(match_id: str, home: TeamRef, away: TeamRef, group: str = "A") -> Match:
    return Match(
        match_id=match_id,
        phase=Phase.GROUP,
        group=group,
        home=home,
        away=away,
        kickoff_utc=datetime(2026, 6, 15, 19, 0, tzinfo=UTC),
        neutral=True,
    )


def uniform_standing_probs(group: str, teams: list[str], tiebreakers: tuple[str, ...]) -> GroupStandingProbs:
    row = (0.25, 0.25, 0.25, 0.25)
    return GroupStandingProbs(
        group=group,
        probs={t: row for t in teams},
        method="enumerate",
        tiebreakers=tiebreakers,
    )
