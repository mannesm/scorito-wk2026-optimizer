"""Shared fixtures: synthetic OddsSnapshots, DevigResults, Matches, TeamRefs. No network."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from scorito_contracts import (
    DevigResult,
    MarketKey,
    Match,
    OddsQuote,
    OddsSnapshot,
    Phase,
    TeamRef,
)


def team(iso3: str, display: str) -> TeamRef:
    return TeamRef(iso3=iso3, display=display, martj42_name=display)


@pytest.fixture
def nld() -> TeamRef:
    return team("NLD", "Netherlands")


@pytest.fixture
def usa() -> TeamRef:
    return team("USA", "United States")


@pytest.fixture
def mex() -> TeamRef:
    return team("MEX", "Mexico")


def make_match(
    match_id: str,
    home: TeamRef,
    away: TeamRef,
    *,
    neutral: bool = True,
    group: str | None = "A",
    phase: Phase = Phase.GROUP,
) -> Match:
    return Match(
        match_id=match_id,
        phase=phase,
        group=group,
        home=home,
        away=away,
        kickoff_utc=datetime(2026, 6, 15, 19, 0, tzinfo=UTC),
        neutral=neutral,
    )


def odds_snapshot(
    match_id: str,
    home_o: float,
    draw_o: float,
    away_o: float,
    over_o: float,
    under_o: float,
    *,
    bookmaker: str = "pinnacle",
    home_label: str = "home",
    away_label: str = "away",
    include_totals: bool = True,
    three_way: bool = True,
) -> OddsSnapshot:
    quotes = []
    if three_way:
        quotes.append(
            OddsQuote(
                market=MarketKey.H2H_3WAY.value,
                bookmaker=bookmaker,
                outcomes={home_label: home_o, "draw": draw_o, away_label: away_o},
            )
        )
    else:
        quotes.append(
            OddsQuote(
                market=MarketKey.H2H.value,
                bookmaker=bookmaker,
                outcomes={home_label: home_o, away_label: away_o},
            )
        )
    if include_totals:
        quotes.append(
            OddsQuote(
                market=MarketKey.TOTALS.value,
                bookmaker=bookmaker,
                outcomes={"over": over_o, "under": under_o},
            )
        )
    return OddsSnapshot(
        match_id=match_id,
        pulled_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
        region="eu",
        quotes=tuple(quotes),
    )


@pytest.fixture
def even_odds() -> OddsSnapshot:
    # roughly even match with modest vig, total ~2.5
    return odds_snapshot("EVEN", 2.6, 3.2, 2.9, 1.95, 1.95)


@pytest.fixture
def favorite_odds() -> OddsSnapshot:
    # strong home favorite, lower total
    return odds_snapshot("FAV", 1.35, 5.0, 9.5, 2.1, 1.78)


@pytest.fixture
def known_devig() -> DevigResult:
    """A hand-buildable de-vigged target (already summing to 1, used for round-trip)."""
    return DevigResult(p_home=0.50, p_draw=0.27, p_away=0.23, p_over_2_5=0.52)
