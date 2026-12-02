"""Service routing: MARKET when odds present, HISTORY/raise when not; standings via FixtureDraw."""

from __future__ import annotations

import pytest
from scorito_contracts import FixtureDraw, GridSource
from scorito_match_model import MatchModelService, MatchProbabilityProvider
from scorito_match_model.errors import DevigError

from .conftest import make_match, odds_snapshot, team


def test_service_satisfies_protocol() -> None:
    svc = MatchModelService()
    assert isinstance(svc, MatchProbabilityProvider)


def test_market_path_returns_market_grid(nld, usa) -> None:
    svc = MatchModelService()
    match = make_match("M1", nld, usa, neutral=True)
    snap = odds_snapshot("M1", 2.0, 3.4, 3.6, 1.9, 2.0)
    grid = svc.grid(match, snap)
    assert grid.source == GridSource.MARKET
    assert grid.rho == svc.settings.fixed_rho
    assert grid.match_id == "M1"


def test_no_odds_no_history_raises(nld, usa) -> None:
    svc = MatchModelService(history=None)
    match = make_match("M2", nld, usa)
    with pytest.raises(DevigError, match="no HistoryModel"):
        svc.grid(match, None)


def test_unusable_book_no_history_raises(nld, usa) -> None:
    svc = MatchModelService(history=None)
    match = make_match("M3", nld, usa)
    snap = odds_snapshot("M3", 2.0, 3.4, 3.6, 0, 0, include_totals=False)
    with pytest.raises(DevigError):
        svc.grid(match, snap)


class _StubHistory:
    """Minimal HistoryModel stand-in to verify fallback routing without a penaltyblog fit."""

    def grid(self, match, max_goals=10):
        from scorito_contracts import ScoreGrid

        n = (max_goals or 3) + 1
        matrix = [[0.0] * n for _ in range(n)]
        matrix[1][1] = 1.0
        return ScoreGrid(
            match_id=match.match_id,
            max_goals=max_goals,
            matrix=tuple(tuple(r) for r in matrix),
            source=GridSource.HISTORY,
        )


def test_unusable_book_routes_to_history(nld, usa) -> None:
    svc = MatchModelService(history=_StubHistory())
    match = make_match("M4", nld, usa)
    snap = odds_snapshot("M4", 2.0, 3.4, 3.6, 0, 0, include_totals=False)
    grid = svc.grid(match, snap)
    assert grid.source == GridSource.HISTORY


def test_none_odds_routes_to_history(nld, usa) -> None:
    svc = MatchModelService(history=_StubHistory())
    match = make_match("M5", nld, usa)
    grid = svc.grid(match, None)
    assert grid.source == GridSource.HISTORY


def test_service_standings_from_fixture_draw() -> None:
    from scorito_match_model.config import MatchModelSettings

    a, b, c, d = (team(x, x) for x in ("AAA", "BBB", "CCC", "DDD"))
    matches = []
    odds_map = {}
    import itertools

    pairs = list(itertools.combinations([a, b, c, d], 2))
    for home, away in pairs:
        mid = f"{home.iso3}-{away.iso3}"
        matches.append(make_match(mid, home, away, group="A"))
        odds_map[mid] = odds_snapshot(mid, 2.2, 3.3, 3.2, 1.95, 1.95)
    draw = FixtureDraw(matches=tuple(matches), groups={"A": (a, b, c, d)})

    # real DC market grids have wide support -> use the MC simulate path (fast, validates routing).
    svc = MatchModelService(
        settings=MatchModelSettings(standings_method="simulate", standings_sim_draws=20000)
    )
    grids = {m.match_id: svc.grid(m, odds_map[m.match_id]) for m in matches}
    gsp = svc.standings("A", draw, grids)
    assert gsp.group == "A"
    for t in (a, b, c, d):
        assert sum(gsp.probs[t.iso3]) == pytest.approx(1.0, abs=1e-6)
    for pos in range(4):
        assert sum(gsp.probs[t.iso3][pos] for t in (a, b, c, d)) == pytest.approx(1.0, abs=1e-6)
