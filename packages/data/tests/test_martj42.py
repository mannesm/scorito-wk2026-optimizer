"""martj42 loaders: NA filter, 72-match draw, 12 groups, host neutral flags, 8-col goalscorers."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from scorito_contracts import NetworkDisabledError, Phase
from scorito_data.cache import ParquetCache, cache_key
from scorito_data.martj42 import (
    _FILES,
    HistoryFrames,
    load_fixture_draw,
    load_history,
)

AS_OF = date(2026, 6, 9)


def _seed(cache: ParquetCache, fixtures_dir: Path) -> None:
    """Write the martj42 fixture CSVs into the cache so loaders read offline."""
    mapping = {
        "martj42_results": "martj42/results.head.csv",
        "martj42_goalscorers": "martj42/goalscorers.head.csv",
        "martj42_shootouts": "martj42/shootouts.head.csv",
        "martj42_former_names": "martj42/former_names.csv",
    }
    for source, rel in mapping.items():
        fname = _FILES[source][0]
        key = cache_key(source, {"file": fname}, AS_OF)
        raw = (fixtures_dir / rel).read_bytes()
        cache.put_raw(key, raw, {"seed": True}, ext="csv")


async def test_fixture_draw_has_72_matches_and_12_groups(cache, fixtures_dir) -> None:
    _seed(cache, fixtures_dir)
    draw = await load_fixture_draw(as_of=AS_OF, cache=cache)
    assert len(draw.matches) == 72
    assert sorted(draw.groups.keys()) == list("ABCDEFGHIJKL")
    for letter, teams in draw.groups.items():
        assert len(teams) == 4, f"group {letter} should have 4 teams"
    assert all(m.phase == Phase.GROUP for m in draw.matches)


async def test_host_neutral_flags(cache, fixtures_dir) -> None:
    _seed(cache, fixtures_dir)
    draw = await load_fixture_draw(as_of=AS_OF, cache=cache)
    hosts = {"MEX": "A", "CAN": "B", "USA": "D"}
    non_neutral = [m for m in draw.matches if not m.neutral]
    # exactly 9 host home games (3 hosts x 3 group games each)
    assert len(non_neutral) == 9
    for m in non_neutral:
        assert m.home.iso3 in hosts
        assert hosts[m.home.iso3] == m.group
        assert m.neutral is False
    # every other group match is neutral
    for m in draw.matches:
        if m not in non_neutral:
            assert m.neutral is True


async def test_history_filters_na_rows(cache, fixtures_dir) -> None:
    _seed(cache, fixtures_dir)
    hist: HistoryFrames = await load_history(as_of=AS_OF, cache=cache)
    # zero NA rows; scores are ints
    assert (hist.results["home_score"].astype(str) == "NA").sum() == 0
    assert (hist.results["away_score"].astype(str) == "NA").sum() == 0
    assert hist.results["home_score"].dtype.kind in "iu"
    assert hist.results["away_score"].dtype.kind in "iu"


async def test_goalscorers_has_8_columns_incl_minute(cache, fixtures_dir) -> None:
    _seed(cache, fixtures_dir)
    hist = await load_history(as_of=AS_OF, cache=cache)
    cols = list(hist.goalscorers.columns)
    assert cols == ["date", "home_team", "away_team", "team", "scorer", "minute", "own_goal", "penalty"]
    assert len(cols) == 8
    assert hist.goalscorers["own_goal"].dtype == bool
    assert hist.goalscorers["penalty"].dtype == bool
    # minute is numeric (typed row exposes it)
    assert bool(hist.goalscorers["minute"].notna().any())


async def test_cache_miss_raises_network_disabled(cache) -> None:
    # NETWORK_DISABLED is set by the autouse fixture; an unseeded cache must raise, not fetch.
    with pytest.raises(NetworkDisabledError):
        await load_fixture_draw(as_of=AS_OF, cache=cache)
