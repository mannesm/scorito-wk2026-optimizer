"""Odds: budget guard, credit counter, OddsSnapshot parse, no correct-score, write-once replay."""

from __future__ import annotations

import json
from datetime import date

import pytest
from scorito_contracts import MarketKey, OddsBudgetExceededError, Region
from scorito_data.cache import cache_key
from scorito_data.odds import (
    ALLOWED_MARKETS,
    OddsBudget,
    _redact,
    fetch_odds,
    fetch_outright_futures,
    fetch_scorer_odds,
    map_event_to_snapshot,
    map_scorer_event_to_snapshot,
    parse_outright_futures,
)

AS_OF = date(2026, 6, 9)


def test_cost_is_markets_times_regions() -> None:
    assert OddsBudget.cost(markets=2, regions=1) == 2
    assert OddsBudget.cost(markets=3, regions=2) == 6


def test_budget_guard_raises_and_charges_nothing() -> None:
    b = OddsBudget(budget=3, spent=2)
    assert b.remaining == 1
    with pytest.raises(OddsBudgetExceededError):
        b.reserve(2)  # would push to 4 > 3
    assert b.spent == 2  # unchanged
    assert b.remaining == 1


def test_budget_reserve_decrements() -> None:
    b = OddsBudget(budget=10)
    b.reserve(2)
    assert b.spent == 2 and b.remaining == 8
    b.reserve(2)
    assert b.spent == 4 and b.remaining == 6


def test_no_correct_score_market_allowed() -> None:
    forbidden = {"correct_score", "exact_score"}
    assert forbidden.isdisjoint({str(m) for m in ALLOWED_MARKETS})
    # the allowed set is a subset of known MarketKeys (no exact-score key)
    assert all(str(m) in {mm.value for mm in MarketKey} for m in ALLOWED_MARKETS)


async def test_over_budget_call_performs_no_http(cache, fixtures_dir) -> None:
    # budget too small to afford 2 credits => raise before any HTTP (NETWORK_DISABLED is on anyway)
    b = OddsBudget(budget=1)
    with pytest.raises(OddsBudgetExceededError):
        await fetch_odds(
            markets=[MarketKey.H2H, MarketKey.TOTALS],
            regions=[Region.EU],
            as_of=AS_OF,
            budget=b,
            cache=cache,
        )
    assert b.spent == 0


async def test_historical_endpoint_refused_on_live_path() -> None:
    # The live bulk path must NEVER hit the 10x /v4/historical endpoint; it now redirects callers to
    # fetch_historical_odds via a ValueError (no longer a free-tier OddsBudgetExceededError).
    with pytest.raises(ValueError, match="fetch_historical_odds"):
        await fetch_odds(
            markets=[MarketKey.H2H],
            regions=[Region.EU],
            as_of=AS_OF,
            budget=OddsBudget(budget=500),
            historical=True,
        )


def test_map_event_to_snapshot_parses_fixture(fixtures_dir) -> None:
    data = json.loads((fixtures_dir / "odds" / "odds_fifa_sample.json").read_text())
    snap = map_event_to_snapshot(data[0], Region.EU)
    assert snap.match_id == data[0]["id"]
    assert snap.region == "eu"
    assert len(snap.quotes) >= 1
    markets = {q.market for q in snap.quotes}
    assert "h2h" in markets
    # h2h outcomes are decimal odds (floats > 1)
    h2h = next(q for q in snap.quotes if q.market == "h2h")
    assert all(isinstance(v, float) and v > 1.0 for v in h2h.outcomes.values())
    # totals carry a line in the label (e.g. "Over 2.5")
    if any(q.market == "totals" for q in snap.quotes):
        tot = next(q for q in snap.quotes if q.market == "totals")
        assert any(("Over" in k or "Under" in k) for k in tot.outcomes)


async def test_cache_hit_is_zero_credits(cache, fixtures_dir) -> None:
    """A recorded snapshot replays from cache with ZERO credit charge (idempotency #9)."""
    raw = (fixtures_dir / "odds" / "odds_fifa_sample.json").read_bytes()
    params = {
        "sport": "soccer_fifa_world_cup",
        "markets": sorted([str(MarketKey.H2H), str(MarketKey.TOTALS)]),
        "regions": [str(Region.EU)],
    }
    key = cache_key("odds_fifa", params, AS_OF)
    cache.put_raw(key, raw, {"credits_spent": 2}, ext="json", write_once=True)

    b = OddsBudget(budget=500)
    snaps = await fetch_odds(
        markets=[MarketKey.H2H, MarketKey.TOTALS],
        regions=[Region.EU],
        as_of=AS_OF,
        budget=b,
        cache=cache,
    )
    assert b.spent == 0  # cache hit => no credit charge
    assert len(snaps) == len(json.loads(raw))
    assert all(s.quotes for s in snaps)


def test_disallowed_market_rejected() -> None:
    from scorito_data.odds import _validate_markets

    with pytest.raises(ValueError):
        _validate_markets([MarketKey.SPREADS])  # not in WP1 allowed set
    with pytest.raises(ValueError):
        _validate_markets([MarketKey.BTTS])


# ----------------------------------------------------------------- security: apiKey redaction

_FAKE_KEY = "0c91deadbeef0c91deadbeef0c910000"


def test_redact_strips_apikey_query_param() -> None:
    url = f"https://api.the-odds-api.com/v4/sports/x/odds?apiKey={_FAKE_KEY}&regions=eu"
    red = _redact(url, _FAKE_KEY)
    assert _FAKE_KEY not in red
    assert "apiKey=REDACTED" in red
    # also scrubs a bare literal occurrence of the key (no apiKey= prefix)
    assert _FAKE_KEY not in _redact(f"failed for key {_FAKE_KEY}", _FAKE_KEY)


async def test_no_apikey_in_raised_message(cache, monkeypatch, capsys) -> None:
    """A live odds attempt that fails must never surface the apiKey in logs or the raised message."""
    import scorito_data.odds as odds_mod

    monkeypatch.delenv("NETWORK_DISABLED", raising=False)
    monkeypatch.setattr(odds_mod.settings(), "odds_api_key", _FAKE_KEY, raising=False)

    class _Resp:
        status_code = 401
        text = (
            "Unauthorized for "
            f"https://api.the-odds-api.com/v4/sports/x/odds?apiKey={_FAKE_KEY}&regions=eu"
        )

    async def _fake_get(url, params, api_key):  # noqa: ANN001
        assert params.get("apiKey") == _FAKE_KEY  # key passed as param, not pre-baked into logged URL
        return _Resp()

    monkeypatch.setattr(odds_mod, "_safe_get", _fake_get)

    with pytest.raises(Exception) as exc:  # noqa: PT011
        await fetch_odds(
            markets=[MarketKey.H2H, MarketKey.TOTALS],
            regions=[Region.EU],
            as_of=AS_OF,
            budget=OddsBudget(budget=500),
            cache=cache,
        )
    assert _FAKE_KEY not in str(exc.value)
    # nothing logged to stdout/stderr contains the key either
    captured = capsys.readouterr()
    assert _FAKE_KEY not in captured.out
    assert _FAKE_KEY not in captured.err


# ----------------------------------------------------------------- event-level scorer odds


def test_map_scorer_event_to_snapshot(fixtures_dir) -> None:
    data = json.loads((fixtures_dir / "odds" / "scorer_event_sample.json").read_text())
    snap = map_scorer_event_to_snapshot(data, Region.EU)
    assert snap.match_id == data["id"]
    assert snap.region == "eu"
    assert snap.quotes
    q = snap.quotes[0]
    assert q.market == str(MarketKey.SCORER_ANYTIME)
    # outcomes are {player_display_name: yes_decimal_odds}; no "Yes"/"No" labels, real names
    assert "Yes" not in q.outcomes and "No" not in q.outcomes
    assert any("Ruvalcaba" in name for name in q.outcomes)
    assert all(isinstance(v, float) and v > 1.0 for v in q.outcomes.values())


async def test_fetch_scorer_odds_cache_hit_one_credit_each(cache, fixtures_dir) -> None:
    """Per-event write-once cache: a seeded event replays at zero credits."""
    data = json.loads((fixtures_dir / "odds" / "scorer_event_sample.json").read_text())
    event_id = data["id"]
    params_for_key = {
        "sport": "soccer_fifa_world_cup",
        "event": event_id,
        "markets": [str(MarketKey.SCORER_ANYTIME)],
        "regions": [str(Region.EU)],
    }
    key = cache_key("odds_scorer", params_for_key, AS_OF)
    cache.put_raw(key, json.dumps(data).encode(), {"credits_spent": 1}, ext="json", write_once=True)

    b = OddsBudget(budget=500)
    snaps = await fetch_scorer_odds([event_id], region=Region.EU, as_of=AS_OF, budget=b, cache=cache)
    assert b.spent == 0  # cache hit => no credit charge
    assert len(snaps) == 1
    assert snaps[0].match_id == event_id
    assert snaps[0].quotes


async def test_fetch_scorer_odds_skips_failed_event(cache, fixtures_dir, monkeypatch) -> None:
    """A 422/404 on one event is skipped; the rest of the batch still returns."""
    import scorito_data.odds as odds_mod

    data = json.loads((fixtures_dir / "odds" / "scorer_event_sample.json").read_text())
    good_id = data["id"]
    bad_id = "deadbeefdeadbeefdeadbeefdeadbeef"

    # allow the mock network path + inject a fake key
    monkeypatch.delenv("NETWORK_DISABLED", raising=False)
    monkeypatch.setattr(odds_mod.settings(), "odds_api_key", _FAKE_KEY, raising=False)

    class _Resp:
        def __init__(self, status: int, content: bytes) -> None:
            self.status_code = status
            self._content = content
            self.headers: dict[str, str] = {}
            self.text = content.decode() if content else ""

        @property
        def content(self) -> bytes:
            return self._content

    async def _fake_get(url, params, api_key):  # noqa: ANN001
        if bad_id in url:
            return _Resp(422, b"")  # event has no scorer market yet
        return _Resp(200, json.dumps(data).encode())

    monkeypatch.setattr(odds_mod, "_safe_get", _fake_get)

    b = OddsBudget(budget=500)
    snaps = await fetch_scorer_odds(
        [bad_id, good_id], region=Region.EU, as_of=AS_OF, budget=b, cache=cache
    )
    # bad event skipped (no crash), good event fetched & charged exactly 1 credit
    assert len(snaps) == 1
    assert snaps[0].match_id == good_id
    assert b.spent == 1


async def test_fetch_scorer_odds_budget_guard(cache, fixtures_dir) -> None:
    """An event call that would exceed the budget raises before any HTTP (and charges nothing)."""
    data = json.loads((fixtures_dir / "odds" / "scorer_event_sample.json").read_text())
    b = OddsBudget(budget=0)  # cannot afford even 1 credit
    with pytest.raises(OddsBudgetExceededError):
        await fetch_scorer_odds([data["id"]], region=Region.EU, as_of=AS_OF, budget=b, cache=cache)
    assert b.spent == 0


# ----------------------------------------------------------------- tournament-winner outrights


def test_outrights_market_is_allowed() -> None:
    assert str(MarketKey.OUTRIGHTS) == "outrights"
    assert MarketKey.OUTRIGHTS in ALLOWED_MARKETS


def test_parse_outright_futures_one_event_many_outcomes(fixtures_dir) -> None:
    """The 'one event, many team outcomes' shape: outcomes -> {team: median decimal odds}."""
    raw = (fixtures_dir / "odds" / "outrights_sample.json").read_bytes()
    futures = parse_outright_futures(raw)
    # every team in the (single) event appears, keyed by the bookmaker spelling
    assert {"Spain", "France", "Brazil", "USA", "South Korea"} <= set(futures)
    # median across the two books (northbet 6.0, lakeside 6.2 -> 6.1 for Spain)
    assert futures["Spain"] == pytest.approx((6.0 + 6.2) / 2)
    assert all(v > 1.0 for v in futures.values())


def test_parse_outright_futures_many_events_shape(fixtures_dir) -> None:
    """Defensive 'many events' shape: each event carries ONE team outcome — still aggregated."""
    many_events = [
        {
            "id": f"ev_{team}",
            "sport_key": "soccer_fifa_world_cup",
            "bookmakers": [
                {
                    "key": "northbet",
                    "markets": [
                        {"key": "outrights", "outcomes": [{"name": team, "price": price}]}
                    ],
                }
            ],
        }
        for team, price in (("Spain", 5.5), ("France", 6.0), ("Brazil", 8.0))
    ]
    futures = parse_outright_futures(json.dumps(many_events).encode())
    assert futures == {"Spain": 5.5, "France": 6.0, "Brazil": 8.0}


def test_parse_outright_futures_rejects_wrong_market() -> None:
    """An h2h-only response (no outrights market anywhere) raises rather than returning {}."""
    h2h_only = [
        {
            "id": "x",
            "bookmakers": [
                {"key": "p", "markets": [{"key": "h2h", "outcomes": [{"name": "A", "price": 2.0}]}]}
            ],
        }
    ]
    with pytest.raises(Exception, match="outrights"):  # noqa: PT011  UpstreamSchemaError
        parse_outright_futures(json.dumps(h2h_only).encode())


def test_parse_outright_futures_rejects_non_list() -> None:
    with pytest.raises(Exception, match="not a list"):  # noqa: PT011  UpstreamSchemaError
        parse_outright_futures(json.dumps({"data": []}).encode())


async def test_fetch_outright_futures_cache_hit_zero_credits(cache, fixtures_dir) -> None:
    """A recorded outrights snapshot replays from cache at ZERO credits (write-once + 1-credit cost)."""
    from scorito_data.cache import cache_key

    raw = (fixtures_dir / "odds" / "outrights_sample.json").read_bytes()
    params = {
        # the dedicated winner sport (fetch_outright_futures default)
        "sport": "soccer_fifa_world_cup_winner",
        "markets": [str(MarketKey.OUTRIGHTS)],
        "regions": [str(Region.EU)],
    }
    key = cache_key("odds_outrights", params, AS_OF)
    cache.put_raw(key, raw, {"credits_spent": 1}, ext="json", write_once=True)

    b = OddsBudget(budget=500)
    futures = await fetch_outright_futures(
        regions=[Region.EU], budget=b, cache=cache, as_of=AS_OF
    )
    assert b.spent == 0  # cache hit => no credit charge
    assert futures["Spain"] == pytest.approx((6.0 + 6.2) / 2)


async def test_fetch_outright_futures_budget_guard(cache, fixtures_dir) -> None:
    """An over-budget outrights call raises before any HTTP (and charges nothing)."""
    b = OddsBudget(budget=0)  # cannot afford even 1 credit
    with pytest.raises(OddsBudgetExceededError):
        await fetch_outright_futures(regions=[Region.EU], budget=b, cache=cache, as_of=AS_OF)
    assert b.spent == 0


async def test_fetch_outright_futures_costs_one_credit_live(cache, fixtures_dir, monkeypatch) -> None:
    """A live (cache-miss) outrights call costs exactly 1 credit and writes the snapshot once."""
    import scorito_data.odds as odds_mod

    raw = (fixtures_dir / "odds" / "outrights_sample.json").read_bytes()
    monkeypatch.delenv("NETWORK_DISABLED", raising=False)
    monkeypatch.setattr(odds_mod.settings(), "odds_api_key", _FAKE_KEY, raising=False)

    class _Resp:
        status_code = 200
        headers = {"x-requests-remaining": "499", "x-requests-used": "1"}
        content = raw
        text = ""

    async def _fake_get(url, params, api_key):  # noqa: ANN001
        assert params["markets"] == "outrights"
        assert params.get("apiKey") == _FAKE_KEY
        return _Resp()

    monkeypatch.setattr(odds_mod, "_safe_get", _fake_get)

    b = OddsBudget(budget=500)
    futures = await fetch_outright_futures(regions=[Region.EU], budget=b, cache=cache, as_of=AS_OF)
    assert b.spent == 1  # 1 market x 1 region
    assert "Spain" in futures
    # second call now hits the write-once cache => zero further credits
    futures2 = await fetch_outright_futures(regions=[Region.EU], budget=b, cache=cache, as_of=AS_OF)
    assert b.spent == 1
    assert futures2 == futures
