"""Historical (/v4/historical) odds: 10x cost, wrapper unwrap, write-once replay, budget guard.

All offline: the wrapper payload is an INLINE JSON fixture (mimicking The Odds API shape). The one
test that exercises the network path monkeypatches ``network_disabled`` + ``_safe_get`` so NO real
socket is opened (the autouse offline fixture still blocks sockets as a backstop).
"""

from __future__ import annotations

import json
from datetime import date

import pytest
from scorito_contracts import MarketKey, OddsBudgetExceededError, Region, UpstreamSchemaError
from scorito_data.cache import cache_key
from scorito_data.odds import (
    OddsBudget,
    fetch_historical_odds,
    fetch_historical_snapshot,
    parse_historical_snapshot,
)

SNAPSHOT_ISO = "2022-12-18T14:00:00Z"
AS_OF = date(2022, 12, 18)
_FAKE_KEY = "0c91deadbeef0c91deadbeef0c910000"


# A /v4/historical wrapper: {"timestamp", "previous_timestamp", "next_timestamp", "data": [<event>]}.
# Each event is the SAME shape as a live event (h2h 3-way + totals).
def _wrapper_payload() -> dict:
    return {
        "timestamp": "2022-12-18T13:55:31Z",
        "previous_timestamp": "2022-12-18T13:45:31Z",
        "next_timestamp": "2022-12-18T14:05:31Z",
        "data": [
            {
                "id": "hist_arg_fra_final",
                "sport_key": "soccer_fifa_world_cup",
                "commence_time": "2022-12-18T15:00:00Z",
                "home_team": "Argentina",
                "away_team": "France",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "title": "Pinnacle",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Argentina", "price": 2.45},
                                    {"name": "France", "price": 3.05},
                                    {"name": "Draw", "price": 3.15},
                                ],
                            },
                            {
                                "key": "totals",
                                "outcomes": [
                                    {"name": "Over", "price": 1.95, "point": 2.5},
                                    {"name": "Under", "price": 1.95, "point": 2.5},
                                ],
                            },
                        ],
                    }
                ],
            },
            {
                "id": "hist_cro_mar_third",
                "sport_key": "soccer_fifa_world_cup",
                "commence_time": "2022-12-17T15:00:00Z",
                "home_team": "Croatia",
                "away_team": "Morocco",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "title": "Pinnacle",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Croatia", "price": 2.10},
                                    {"name": "Morocco", "price": 3.70},
                                    {"name": "Draw", "price": 3.30},
                                ],
                            }
                        ],
                    }
                ],
            },
        ],
    }


# --------------------------------------------------------------------------- cost is 10x


def test_historical_cost_is_ten_times() -> None:
    # markets x regions x 10
    assert OddsBudget.cost(markets=2, regions=1, historical=True) == 20
    assert OddsBudget.cost(markets=3, regions=2, historical=True) == 60
    # live cost (default) unchanged
    assert OddsBudget.cost(markets=2, regions=1) == 2
    assert OddsBudget.cost(markets=2, regions=1, historical=False) == 2


# --------------------------------------------------------------------------- wrapper unwrap


def test_parse_historical_snapshot_unwraps_data() -> None:
    raw = json.dumps(_wrapper_payload()).encode()
    parsed = parse_historical_snapshot(raw, Region.EU)
    assert parsed.timestamp == "2022-12-18T13:55:31Z"
    assert len(parsed.snapshots) == 2
    final = next(s for s in parsed.snapshots if s.match_id == "hist_arg_fra_final")
    assert final.region == "eu"
    markets = {q.market for q in final.quotes}
    assert "h2h" in markets and "totals" in markets
    h2h = next(q for q in final.quotes if q.market == "h2h")
    assert set(h2h.outcomes) == {"Argentina", "France", "Draw"}
    assert all(isinstance(v, float) and v > 1.0 for v in h2h.outcomes.values())


def test_parse_historical_snapshot_captures_commence_times() -> None:
    """The de-wrapper exposes a per-event commence_time side map (kickoff) for the pre-kickoff baseline."""
    parsed = parse_historical_snapshot(json.dumps(_wrapper_payload()).encode(), Region.EU)
    assert parsed.commence_times["hist_arg_fra_final"] == "2022-12-18T15:00:00Z"
    assert parsed.commence_times["hist_cro_mar_third"] == "2022-12-17T15:00:00Z"
    # every event with a commence_time appears in the map
    assert set(parsed.commence_times) == {"hist_arg_fra_final", "hist_cro_mar_third"}


def test_parse_historical_snapshot_missing_data_raises() -> None:
    with pytest.raises(UpstreamSchemaError):
        parse_historical_snapshot(json.dumps({"timestamp": "x"}).encode(), Region.EU)
    # 'data' present but not a list
    with pytest.raises(UpstreamSchemaError):
        parse_historical_snapshot(json.dumps({"data": {"not": "a list"}}).encode(), Region.EU)
    # a bare list (the LIVE shape) is NOT a valid historical payload
    with pytest.raises(UpstreamSchemaError):
        parse_historical_snapshot(json.dumps([]).encode(), Region.EU)


# --------------------------------------------------------------------------- budget guard


async def test_historical_over_budget_raises_before_http(cache) -> None:
    """A 20-credit call against a 10-credit budget raises BEFORE any HTTP (charges nothing)."""
    b = OddsBudget(budget=10)  # cannot afford 2 markets x 1 region x 10 = 20
    with pytest.raises(OddsBudgetExceededError):
        await fetch_historical_odds(
            sport_key="soccer_fifa_world_cup",
            snapshot_iso=SNAPSHOT_ISO,
            markets=[MarketKey.H2H, MarketKey.TOTALS],
            regions=[Region.EU],
            budget=b,
            cache=cache,
        )
    assert b.spent == 0


# --------------------------------------------------------------------------- cache hit = 0 credits


async def test_historical_cache_hit_zero_credits_no_http(cache, monkeypatch) -> None:
    """A recorded historical snapshot replays from cache at ZERO credits and performs NO HTTP."""
    import scorito_data.odds as odds_mod

    raw = json.dumps(_wrapper_payload()).encode()
    params = {
        "sport": "soccer_fifa_world_cup",
        "markets": sorted([str(MarketKey.H2H), str(MarketKey.TOTALS)]),
        "regions": [str(Region.EU)],
        "date": SNAPSHOT_ISO,
    }
    key = cache_key("odds_hist", params, AS_OF)
    cache.put_raw(key, raw, {"credits_spent": 20}, ext="json", write_once=True)

    # _safe_get MUST NOT be called on a cache hit — make it explode if it is.
    async def _explode(url, params, api_key):  # noqa: ANN001
        raise AssertionError("_safe_get must not be called on a cache hit")

    monkeypatch.setattr(odds_mod, "_safe_get", _explode)

    b = OddsBudget(budget=500)
    snaps = await fetch_historical_odds(
        sport_key="soccer_fifa_world_cup",
        snapshot_iso=SNAPSHOT_ISO,
        markets=[MarketKey.H2H, MarketKey.TOTALS],
        regions=[Region.EU],
        budget=b,
        cache=cache,
    )
    assert b.spent == 0  # cache hit => no credit charge
    assert len(snaps) == 2
    assert {s.match_id for s in snaps} == {"hist_arg_fra_final", "hist_cro_mar_third"}


async def test_fetch_historical_snapshot_returns_commence_times(cache, monkeypatch) -> None:
    """fetch_historical_snapshot surfaces the commence_times side map (cache-hit, zero credits)."""
    import scorito_data.odds as odds_mod

    raw = json.dumps(_wrapper_payload()).encode()
    params = {
        "sport": "soccer_fifa_world_cup",
        "markets": sorted([str(MarketKey.H2H), str(MarketKey.TOTALS)]),
        "regions": [str(Region.EU)],
        "date": SNAPSHOT_ISO,
    }
    key = cache_key("odds_hist", params, AS_OF)
    cache.put_raw(key, raw, {"credits_spent": 20}, ext="json", write_once=True)

    async def _explode(url, params, api_key):  # noqa: ANN001
        raise AssertionError("_safe_get must not be called on a cache hit")

    monkeypatch.setattr(odds_mod, "_safe_get", _explode)

    b = OddsBudget(budget=500)
    parsed = await fetch_historical_snapshot(
        sport_key="soccer_fifa_world_cup",
        snapshot_iso=SNAPSHOT_ISO,
        markets=[MarketKey.H2H, MarketKey.TOTALS],
        regions=[Region.EU],
        budget=b,
        cache=cache,
    )
    assert b.spent == 0
    assert parsed.timestamp == "2022-12-18T13:55:31Z"
    assert parsed.commence_times["hist_arg_fra_final"] == "2022-12-18T15:00:00Z"
    assert len(parsed.snapshots) == 2


# --------------------------------------------------------------------------- miss -> HTTP -> reserve


async def test_historical_miss_fetches_charges_and_caches_write_once(cache, monkeypatch) -> None:
    """On a cache miss the recorded payload is fetched, charged 20 credits, and cached write-once."""
    import scorito_data.odds as odds_mod

    monkeypatch.setattr(odds_mod, "network_disabled", lambda: False)
    monkeypatch.setattr(odds_mod.settings(), "odds_api_key", _FAKE_KEY, raising=False)

    raw = json.dumps(_wrapper_payload()).encode()

    class _Resp:
        status_code = 200
        headers = {"x-requests-remaining": "19980", "x-requests-used": "20"}

        @property
        def content(self) -> bytes:
            return raw

    calls: list[str] = []

    async def _fake_get(url, params, api_key):  # noqa: ANN001
        calls.append(url)
        assert params.get("date") == SNAPSHOT_ISO  # date threaded to the historical endpoint
        assert params.get("apiKey") == _FAKE_KEY  # key passed as a param, not pre-baked into the URL
        assert "/historical/sports/" in url
        return _Resp()

    monkeypatch.setattr(odds_mod, "_safe_get", _fake_get)

    b = OddsBudget(budget=500)
    snaps = await fetch_historical_odds(
        sport_key="soccer_fifa_world_cup",
        snapshot_iso=SNAPSHOT_ISO,
        markets=[MarketKey.H2H, MarketKey.TOTALS],
        regions=[Region.EU],
        budget=b,
        cache=cache,
    )
    assert len(calls) == 1
    assert b.spent == 20  # 2 markets x 1 region x 10 charged only after the 2xx
    assert len(snaps) == 2

    # a SECOND call replays from the write-once cache: zero further credits, no further HTTP
    snaps2 = await fetch_historical_odds(
        sport_key="soccer_fifa_world_cup",
        snapshot_iso=SNAPSHOT_ISO,
        markets=[MarketKey.H2H, MarketKey.TOTALS],
        regions=[Region.EU],
        budget=b,
        cache=cache,
    )
    assert len(calls) == 1  # no new HTTP
    assert b.spent == 20  # no new charge
    assert {s.match_id for s in snaps2} == {"hist_arg_fra_final", "hist_cro_mar_third"}


# --------------------------------------------------------------------------- offline guard


async def test_historical_miss_offline_raises(cache) -> None:
    """A cache miss under NETWORK_DISABLED raises (the autouse offline fixture sets it)."""
    from scorito_data.errors import NetworkDisabledError

    b = OddsBudget(budget=500)
    with pytest.raises(NetworkDisabledError):
        await fetch_historical_odds(
            sport_key="soccer_fifa_world_cup",
            snapshot_iso=SNAPSHOT_ISO,
            markets=[MarketKey.H2H, MarketKey.TOTALS],
            regions=[Region.EU],
            budget=b,
            cache=cache,
        )
    assert b.spent == 0  # network-disabled miss spends nothing


# --------------------------------------------------------------------------- live path refuses 10x


async def test_fetch_odds_historical_true_now_raises_value_error() -> None:
    """The LIVE bulk path refuses historical=True (no longer a free-tier message) -> ValueError."""
    from scorito_data.odds import fetch_odds

    with pytest.raises(ValueError, match="fetch_historical_odds"):
        await fetch_odds(
            markets=[MarketKey.H2H],
            regions=[Region.EU],
            budget=OddsBudget(budget=500),
            historical=True,
        )
