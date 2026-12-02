"""Shared fixtures: the verified tiebreaker order + small synthetic formats/strengths.

All offline + deterministic. We build tiny hand-controlled :class:`TournamentFormat` objects for the
qualification-logic unit tests, and a full WC2026 format (loaded from config) for the statistical
tests. Strengths are synthetic.
"""

from __future__ import annotations

import numpy as np
import pytest
from scorito_tournament import TeamStrength
from scorito_tournament.format_2026 import (
    GROUP_LETTERS,
    ThirdsSlotting,
    TournamentFormat,
    _default_r32_slots,
)

# The verified WC2026 group tiebreaker order (config/scoring_rules.yaml standings.tiebreakers).
VERIFIED_TIEBREAKERS: tuple[str, ...] = (
    "h2h_points",
    "h2h_goal_difference",
    "h2h_goals_scored",
    "reapply_h2h_among_still_tied",
    "overall_goal_difference",
    "overall_goals_scored",
    "fifa_ranking",
)


@pytest.fixture
def tiebreakers() -> tuple[str, ...]:
    return VERIFIED_TIEBREAKERS


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


def make_format(group_teams: dict[str, list[str]], hosts: dict[str, str] | None = None) -> TournamentFormat:
    """Build a TournamentFormat from a {letter: [4 teams]} map (must cover A..L)."""
    groups = {k: tuple(v) for k, v in group_teams.items()}
    return TournamentFormat(
        groups=groups,
        hosts=hosts or {},
        deadline_utc="2026-06-11T19:00:00+00:00",
        r32_slots=_default_r32_slots(),
        thirds_slotting=ThirdsSlotting(
            slot_group_letters=tuple(GROUP_LETTERS[:8]), table={}, provisional=True
        ),
    )


@pytest.fixture
def format_factory():
    """Expose :func:`make_format` to tests without importing the conftest module by name."""
    return make_format


@pytest.fixture
def synthetic_format() -> TournamentFormat:
    """48 synthetic teams 'A1'..'L4', no hosts. Used for statistical tests."""
    group_teams = {
        letter: [f"{letter}{i}" for i in range(1, 5)] for letter in GROUP_LETTERS
    }
    return make_format(group_teams)


@pytest.fixture
def graded_strengths(synthetic_format: TournamentFormat) -> dict[str, TeamStrength]:
    """One clearly dominant team ('A1'), the rest weak/equal — for P(champion) ordering tests."""
    teams = list(synthetic_format.all_teams())
    strengths: dict[str, TeamStrength] = {}
    for t in teams:
        strengths[t] = TeamStrength.from_rating(0.0, sigma=0.1)
    strengths["A1"] = TeamStrength.from_rating(2.5, sigma=0.1)  # dominant
    return strengths
