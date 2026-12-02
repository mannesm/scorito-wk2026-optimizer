"""Shared builders for orchestration tests (no network; synthetic contract objects).

Builders are exposed via the ``b`` fixture (importlib mode forbids ``from conftest import ...``).
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from scorito_contracts import (
    FixtureDraw,
    GridSource,
    Match,
    OddsQuote,
    OddsSnapshot,
    Phase,
    ScoreGrid,
    TeamRef,
)


def team(iso3: str, display: str, martj42: str | None = None) -> TeamRef:
    return TeamRef(iso3=iso3, display=display, martj42_name=martj42 or display)


def match(mid: str, group: str, home: TeamRef, away: TeamRef, *, neutral: bool = True) -> Match:
    return Match(
        match_id=mid,
        phase=Phase.GROUP,
        group=group,
        home=home,
        away=away,
        kickoff_utc=datetime(2026, 6, 14, 18, 0, tzinfo=UTC),
        neutral=neutral,
    )


def h2h_snapshot(event_id: str, home_label: str, away_label: str, *,
                 home_odds: float, draw_odds: float, away_odds: float,
                 over: float = 1.9, under: float = 1.95) -> OddsSnapshot:
    """An Odds API-shaped snapshot keyed by event id, labels spelled the bookmaker's way."""
    return OddsSnapshot(
        match_id=event_id,
        pulled_at_utc=datetime.now(UTC),
        region="eu",
        quotes=(
            OddsQuote(
                market="h2h",
                bookmaker="pinnacle",
                outcomes={home_label: home_odds, "Draw": draw_odds, away_label: away_odds},
            ),
            OddsQuote(market="totals", bookmaker="pinnacle",
                      outcomes={"Over": over, "Under": under}, point=2.5),
        ),
    )


def lam_grid(mid: str, lam_home: float, lam_away: float) -> ScoreGrid:
    """A trivial 1x1 grid carrying lambda_home/away (enough for strength derivation)."""
    return ScoreGrid(
        match_id=mid,
        max_goals=0,
        matrix=((1.0,),),
        lambda_home=lam_home,
        lambda_away=lam_away,
        rho=-0.13,
        source=GridSource.MARKET,
    )


@pytest.fixture
def b() -> SimpleNamespace:
    """Builder namespace (importlib mode forbids importing these directly)."""
    return SimpleNamespace(
        team=team, match=match, h2h_snapshot=h2h_snapshot, lam_grid=lam_grid, FixtureDraw=FixtureDraw
    )
