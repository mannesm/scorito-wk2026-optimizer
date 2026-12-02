"""Squads: position mapping to Position, PROVISIONAL source, bad-string raises."""

from __future__ import annotations

from datetime import date

import pytest
from scorito_contracts import Position
from scorito_data.cache import cache_key
from scorito_data.errors import PositionMappingError
from scorito_data.squads import load_squads, map_position, parse_squads_html

AS_OF = date(2026, 6, 9)


def test_map_position_all_classes() -> None:
    assert map_position("1 GK") == Position.GK
    assert map_position("2 DF") == Position.DEF
    assert map_position("3 MF") == Position.MID
    assert map_position("4 FW") == Position.ATT
    assert map_position("GK") == Position.GK
    assert map_position("FW (captain)") == Position.ATT


def test_map_position_bad_string_raises() -> None:
    with pytest.raises(PositionMappingError):
        map_position("DEFENDER")  # not an abbreviation we know -> no default-to-MID
    with pytest.raises(PositionMappingError):
        map_position("")


def test_parse_squads_html_fixture(fixtures_dir) -> None:
    html = (fixtures_dir / "wikipedia" / "squads.sample.html").read_text()
    players = parse_squads_html(html)
    assert len(players) >= 2
    teams = {p.team.iso3 for p in players}
    assert "CZE" in teams and "MEX" in teams
    # every player maps to a valid Position and is provisional
    for p in players:
        assert isinstance(p.position, Position)
        assert p.position_source == "provisional"
    assert any(p.position == Position.GK for p in players)


async def test_load_squads_offline_from_cache(cache, fixtures_dir) -> None:
    from scorito_data.squads import SQUADS_URL

    key = cache_key("wikipedia_squads", {"url": SQUADS_URL}, AS_OF)
    raw = (fixtures_dir / "wikipedia" / "squads.sample.html").read_bytes()
    cache.put_raw(key, raw, {"seed": True}, ext="html")
    players = await load_squads(as_of=AS_OF, cache=cache)
    assert players
    assert all(p.position_source == "provisional" for p in players)
