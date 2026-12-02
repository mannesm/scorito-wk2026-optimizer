"""Odds<->fixture join: correct orientation (by iso3, not fuzzy) + alias resolution."""

from __future__ import annotations

from scorito_orchestration.odds_join import join_odds_to_fixtures


def _fixtures(b):  # noqa: ANN001
    usa = b.team("USA", "United States")  # bookmaker often spells this "USA"
    nld = b.team("NLD", "Netherlands")
    m = b.match("G_D_01", "D", usa, nld, neutral=False)  # USA home (host)
    return b.FixtureDraw(matches=(m,), groups={"D": (usa, nld)}), usa, nld


def test_join_preserves_orientation_home_first(b) -> None:  # noqa: ANN001
    fx, _, _ = _fixtures(b)
    snap = b.h2h_snapshot("evt1", "USA", "Netherlands", home_odds=2.0, draw_odds=3.5, away_odds=4.0)
    out = join_odds_to_fixtures(fx, [snap])
    assert "G_D_01" in out
    h2h = next(q for q in out["G_D_01"].quotes if q.market == "h2h")
    assert h2h.outcomes["United States"] == 2.0  # alias USA -> United States, price preserved
    assert h2h.outcomes["Netherlands"] == 4.0
    assert h2h.outcomes["Draw"] == 3.5


def test_join_preserves_orientation_away_first(b) -> None:  # noqa: ANN001
    # bookmaker lists Netherlands (the fixture AWAY team) first — must NOT transpose the grid.
    fx, _, _ = _fixtures(b)
    snap = b.h2h_snapshot("evt2", "Netherlands", "USA", home_odds=4.0, draw_odds=3.5, away_odds=2.0)
    out = join_odds_to_fixtures(fx, [snap])
    h2h = next(q for q in out["G_D_01"].quotes if q.market == "h2h")
    assert h2h.outcomes["United States"] == 2.0  # USA's price stays on USA, not swapped
    assert h2h.outcomes["Netherlands"] == 4.0


def test_unresolved_team_is_skipped_not_crashed(b) -> None:  # noqa: ANN001
    fx, _, _ = _fixtures(b)
    snap = b.h2h_snapshot("e3", "Atlantis", "Wakanda", home_odds=2.0, draw_odds=3.0, away_odds=3.0)
    assert join_odds_to_fixtures(fx, [snap]) == {}  # skipped, no exception


def test_match_id_rekeyed_to_fixture(b) -> None:  # noqa: ANN001
    fx, _, _ = _fixtures(b)
    snap = b.h2h_snapshot("evt9", "USA", "Netherlands", home_odds=2.0, draw_odds=3.5, away_odds=4.0)
    out = join_odds_to_fixtures(fx, [snap])
    assert list(out.keys()) == ["G_D_01"]
    assert out["G_D_01"].match_id == "G_D_01"
