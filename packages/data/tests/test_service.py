"""build_bundle assembles FixtureDraw + OddsSnapshots + Players from cache (offline, deterministic)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from scorito_contracts import FixtureDraw, MarketKey, OddsSnapshot, Player, Region
from scorito_data.cache import ParquetCache, cache_key
from scorito_data.martj42 import _FILES
from scorito_data.odds import OddsBudget
from scorito_data.service import DataBundle, build_bundle
from scorito_data.squads import SQUADS_URL

AS_OF = date(2026, 6, 9)


def _seed_all(cache: ParquetCache, fixtures_dir: Path) -> None:
    # martj42 results (for the fixture draw)
    fname = _FILES["martj42_results"][0]
    cache.put_raw(
        cache_key("martj42_results", {"file": fname}, AS_OF),
        (fixtures_dir / "martj42" / "results.head.csv").read_bytes(),
        {"seed": True},
        ext="csv",
    )
    # squads
    cache.put_raw(
        cache_key("wikipedia_squads", {"url": SQUADS_URL}, AS_OF),
        (fixtures_dir / "wikipedia" / "squads.sample.html").read_bytes(),
        {"seed": True},
        ext="html",
    )
    # odds (write-once)
    params = {
        "sport": "soccer_fifa_world_cup",
        "markets": sorted([str(MarketKey.H2H), str(MarketKey.TOTALS)]),
        "regions": [str(Region.EU)],
    }
    cache.put_raw(
        cache_key("odds_fifa", params, AS_OF),
        (fixtures_dir / "odds" / "odds_fifa_sample.json").read_bytes(),
        {"credits_spent": 2},
        ext="json",
        write_once=True,
    )


async def test_build_bundle_offline(cache, fixtures_dir) -> None:
    _seed_all(cache, fixtures_dir)
    bundle: DataBundle = await build_bundle(
        as_of=AS_OF,
        want_odds=True,
        want_players=True,
        markets=[MarketKey.H2H, MarketKey.TOTALS],
        regions=[Region.EU],
        budget=OddsBudget(budget=500),
        cache=cache,
    )
    # validates as the WP0 frozen Pydantic models
    assert isinstance(bundle.fixtures, FixtureDraw)
    assert len(bundle.fixtures.matches) == 72
    assert all(isinstance(o, OddsSnapshot) for o in bundle.odds)
    assert bundle.odds  # parsed from the recorded snapshot
    assert all(isinstance(p, Player) for p in bundle.players)
    assert bundle.players


async def test_build_bundle_without_odds(cache, fixtures_dir) -> None:
    _seed_all(cache, fixtures_dir)
    bundle = await build_bundle(as_of=AS_OF, want_odds=False, want_players=False, cache=cache)
    assert len(bundle.fixtures.matches) == 72
    assert bundle.odds == []
    assert bundle.players == []
