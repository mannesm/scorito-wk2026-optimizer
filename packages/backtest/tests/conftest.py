"""Shared offline fixtures + helpers for the WP7 backtest tests.

Pure / deterministic / no network / no penaltyblog (the slow real-martj42 walk-forward marks itself
@pytest.mark.slow and imports pb lazily). Helpers build synthetic MatchRecords, ScoreGrids and a toy
Entry so the metric/gate/rule-scoring logic is testable on hand-checkable inputs.

NOTE (repo convention): no tests/__init__.py anywhere (--import-mode=importlib). Shared helpers live
here as plain functions / pytest fixtures, never imported via `from tests.conftest import ...`.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime

import numpy as np
import pytest
from scorito_backtest.walkforward import MatchRecord
from scorito_contracts import (
    Entry,
    GridSource,
    Match,
    Phase,
    ScoreGrid,
    ScorelinePick,
    TeamRef,
    get_settings,
)

# --------------------------------------------------------------------------- teams / matches


def team(iso3: str) -> TeamRef:
    return TeamRef(iso3=iso3, display=iso3, martj42_name=iso3)


def make_match(
    match_id: str,
    home: TeamRef,
    away: TeamRef,
    *,
    kickoff: datetime,
    group: str = "A",
    neutral: bool = True,
) -> Match:
    return Match(
        match_id=match_id,
        phase=Phase.GROUP,
        group=group,
        home=home,
        away=away,
        kickoff_utc=kickoff,
        neutral=neutral,
    )


def make_record(
    match_id: str,
    home_iso: str,
    away_iso: str,
    d: date,
    hg: int,
    ag: int,
    *,
    group: str = "A",
    neutral: bool = True,
) -> MatchRecord:
    m = make_match(
        match_id,
        team(home_iso),
        team(away_iso),
        kickoff=datetime(d.year, d.month, d.day, 18, 0, tzinfo=UTC),
        group=group,
        neutral=neutral,
    )
    return MatchRecord(match=m, match_date=d, home_score=hg, away_score=ag, neutral=neutral)


# --------------------------------------------------------------------------- grids


def grid_from_matrix(match_id: str, matrix, *, source: GridSource = GridSource.MARKET) -> ScoreGrid:
    rows = tuple(tuple(float(x) for x in row) for row in matrix)
    return ScoreGrid(match_id=match_id, max_goals=len(rows) - 1, matrix=rows, source=source)


def poisson_grid(match_id: str, lam_home: float, lam_away: float, *, max_goals: int = 8) -> ScoreGrid:
    h = np.array(
        [math.exp(-lam_home) * lam_home**k / math.factorial(k) for k in range(max_goals + 1)]
    )
    a = np.array(
        [math.exp(-lam_away) * lam_away**k / math.factorial(k) for k in range(max_goals + 1)]
    )
    m = np.outer(h, a)
    m = m / m.sum()
    return grid_from_matrix(match_id, m.tolist(), source=GridSource.HISTORY)


# --------------------------------------------------------------------------- rules


@pytest.fixture(scope="session")
def verified_rules():
    from scorito_contracts import ScoringRules

    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


# --------------------------------------------------------------------------- a toy entry


def toy_group_entry(picks: list[tuple[str, int, int]]) -> Entry:
    """An Entry whose scorelines are (match_id, home_goals, away_goals)."""
    return Entry(
        created_utc=datetime(2026, 6, 11, 19, 0, tzinfo=UTC),
        phase=Phase.GROUP,
        scorelines=tuple(
            ScorelinePick(match_id=mid, home_goals=h, away_goals=a, expected_points=0.0)
            for (mid, h, a) in picks
        ),
        topscorers=(),
    )
