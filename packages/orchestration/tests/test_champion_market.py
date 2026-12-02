"""Market-anchored champion: outright label -> martj42_name name-join + de-vig to P(champion)."""

from __future__ import annotations

import pytest
from scorito_orchestration.champion_market import (
    ChampionMarketError,
    champion_futures_from_outrights,
    resolve_outright_labels_to_martj42,
    team_refs_by_martj42,
)


def _draw(b):  # noqa: ANN001
    # martj42_name differs from display for some teams to exercise the join keys.
    spain = b.team("ESP", "Spain", "Spain")
    france = b.team("FRA", "France", "France")
    usa = b.team("USA", "United States", "USA")  # martj42 'USA', display 'United States'
    korea = b.team("KOR", "Korea Republic", "Korea Republic")  # bookmaker spells 'South Korea'
    fx = b.FixtureDraw(
        matches=(
            b.match("m1", "A", spain, usa),
            b.match("m2", "A", france, korea),
        ),
        groups={"A": (spain, france, usa, korea)},
    )
    return fx


def test_resolve_labels_via_alias_and_exact(b) -> None:  # noqa: ANN001
    fx = _draw(b)
    odds = {"Spain": 5.5, "France": 6.0, "USA": 41.0, "South Korea": 251.0}
    resolved = resolve_outright_labels_to_martj42(odds, fx)
    # USA alias 'usa' -> 'United States' display -> martj42 'USA'; 'South Korea' -> 'Korea Republic'
    assert set(resolved) == {"Spain", "France", "USA", "Korea Republic"}
    assert resolved["Korea Republic"] == 251.0


def test_unresolved_labels_dropped_qualified_kept(b) -> None:  # noqa: ANN001
    fx = _draw(b)
    # 'Italy' did not qualify -> not in the draw -> dropped (futures are a superset). Spain stays.
    odds = {"Spain": 5.5, "France": 6.0, "Italy": 7.0, "USA": 41.0}
    resolved = resolve_outright_labels_to_martj42(odds, fx)
    assert "Italy" not in resolved
    assert {"Spain", "France", "USA"} <= set(resolved)


def test_collision_keeps_sharper_odds(b) -> None:  # noqa: ANN001
    fx = _draw(b)
    # both 'USA' and 'United States' resolve to martj42 'USA'; the sharper (lower) line wins.
    odds = {"USA": 41.0, "United States": 38.0, "Spain": 5.5}
    resolved = resolve_outright_labels_to_martj42(odds, fx)
    assert resolved["USA"] == 38.0


def test_nothing_resolves_raises(b) -> None:  # noqa: ANN001
    fx = _draw(b)
    with pytest.raises(ChampionMarketError, match="champion market source is unusable"):
        resolve_outright_labels_to_martj42({"Italy": 7.0, "Belgium": 9.0}, fx)


def test_empty_odds_raises(b) -> None:  # noqa: ANN001
    fx = _draw(b)
    with pytest.raises(ChampionMarketError, match="empty"):
        resolve_outright_labels_to_martj42({}, fx)


def test_futures_are_martj42_keyed_probabilities(b) -> None:  # noqa: ANN001
    fx = _draw(b)
    odds = {"Spain": 5.5, "France": 6.0, "USA": 41.0, "South Korea": 251.0}
    futures = champion_futures_from_outrights(odds, fx)
    # keyed by martj42_name, sums to 1, sharpest team highest
    assert set(futures) == {"Spain", "France", "USA", "Korea Republic"}
    assert sum(futures.values()) == pytest.approx(1.0, abs=1e-12)
    assert futures["Spain"] > futures["France"] > futures["USA"] > futures["Korea Republic"]
    # de-vig is over the RESOLVED subset only (Italy etc. never steal mass) — re-checked here:
    odds_with_extra = {**odds, "Italy": 7.0}
    futures2 = champion_futures_from_outrights(odds_with_extra, fx)
    assert set(futures2) == set(futures)  # Italy dropped before de-vig
    assert futures2["Spain"] == pytest.approx(futures["Spain"], abs=1e-12)


def test_team_refs_by_martj42(b) -> None:  # noqa: ANN001
    fx = _draw(b)
    refs = team_refs_by_martj42(fx)
    assert set(refs) == {"Spain", "France", "USA", "Korea Republic"}
    assert refs["USA"].display == "United States"
