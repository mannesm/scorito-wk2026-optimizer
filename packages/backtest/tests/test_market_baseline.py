"""market_baseline: pre-kickoff closing line, de-vig + ORIENT, leakage tripwire, honest coverage.

Fully offline: we seed the WRITE-ONCE odds cache with inline /v4/historical wrappers (one for the
DISCOVERY snapshot at 06:00Z, one for the CLOSING snapshot at commence−lead_minutes) so both fetches
are cache HITS (zero credits, no HTTP). This exercises the real two-pass + de-vig + orientation path on
recorded JSON. The autouse offline guard (NETWORK_DISABLED + a socket block) lives in the data package;
here we set NETWORK_DISABLED ourselves as a backstop and rely on the cache hits so no socket is opened.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import pytest

from .conftest import make_record

_MATCH_DATE = date(2022, 12, 18)
_SPORT_KEY = "soccer_fifa_world_cup"
_DISCOVERY_HOUR = 6  # production default
_LEAD_MINUTES = 120  # production default
_COMMENCE_ISO = "2022-12-18T15:00:00Z"  # kickoff for the seeded events
# closing line = commence − lead_minutes = 15:00Z − 120m = 13:00Z
_CLOSING_ISO = "2022-12-18T13:00:00Z"
_DISCOVERY_ISO = f"{_MATCH_DATE.isoformat()}T{_DISCOVERY_HOUR:02d}:00:00Z"


def _seed(cache, snapshot_iso: str, events: list[dict]) -> None:
    """Seed the write-once odds_hist cache for ONE snapshot instant with the given events."""
    from scorito_contracts import MarketKey, Region
    from scorito_data.cache import cache_key

    params = {
        "sport": _SPORT_KEY,
        "markets": sorted([str(MarketKey.H2H), str(MarketKey.TOTALS)]),
        "regions": [str(Region.EU)],
        "date": snapshot_iso,
    }
    key = cache_key("odds_hist", params, _MATCH_DATE)
    payload = {"timestamp": snapshot_iso, "data": events}
    cache.put_raw(key, json.dumps(payload).encode(), {"credits_spent": 20}, ext="json", write_once=True)


def _seed_discovery_and_close(cache, events: list[dict]) -> None:
    """Seed BOTH passes (discovery at 06:00Z, closing at 13:00Z) with the same events."""
    _seed(cache, _DISCOVERY_ISO, events)
    _seed(cache, _CLOSING_ISO, events)


def _h2h_totals_event(
    event_id: str,
    home: str,
    away: str,
    p_home_odds: float,
    p_away_odds: float,
    draw_odds: float,
    *,
    commence_time: str = _COMMENCE_ISO,
) -> dict:
    """One event with commence_time + a 3-way h2h + a totals book (bookmaker's own home/away spelling)."""
    return {
        "id": event_id,
        "home_team": home,
        "away_team": away,
        "commence_time": commence_time,
        "bookmakers": [
            {
                "key": "pinnacle",
                "title": "Pinnacle",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": home, "price": p_home_odds},
                            {"name": away, "price": p_away_odds},
                            {"name": "Draw", "price": draw_odds},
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
    }


@pytest.fixture
def cache(tmp_path):
    from scorito_data.cache import ParquetCache

    return ParquetCache(root=tmp_path / "cache")


def _budget():
    from scorito_data.odds import OddsBudget

    return OddsBudget(budget=500)


def _call(records, cache, **kwargs):
    from scorito_backtest.market_baseline import market_probs_for_records

    return market_probs_for_records(
        records,
        sport_key=_SPORT_KEY,
        budget=_budget(),
        cache=cache,
        **kwargs,
    )


# --------------------------------------------------------------------------- orientation (the invariant)


def test_orientation_swaps_when_event_lists_teams_opposite(cache, monkeypatch) -> None:
    """The event lists the teams in the OPPOSITE home/away order; the result must be SWAPPED.

    Event: home=France (short odds), away=Argentina (long odds). Record: home=Argentina, away=France.
    => For the RECORD, p_home (Argentina) must be the SMALL prob, p_away (France) the LARGE prob.
    """
    monkeypatch.setenv("NETWORK_DISABLED", "1")
    ev = _h2h_totals_event(
        "e1", home="France", away="Argentina", p_home_odds=1.50, p_away_odds=6.0, draw_odds=4.0
    )
    _seed_discovery_and_close(cache, [ev])

    rec = make_record("M_ARG_FRA", "Argentina", "France", _MATCH_DATE, 3, 3)  # record home=Argentina
    out = _call([rec], cache)

    assert "M_ARG_FRA" in out
    p_home, p_draw, p_away = out["M_ARG_FRA"]
    assert abs(p_home + p_draw + p_away - 1.0) < 1e-9
    assert p_away > p_home, "France (record AWAY) should carry the larger prob after orientation"


def test_orientation_keeps_order_when_event_matches_record(cache, monkeypatch) -> None:
    """Event home == record home: probabilities are kept (no swap)."""
    monkeypatch.setenv("NETWORK_DISABLED", "1")
    ev = _h2h_totals_event(
        "e1", home="Argentina", away="France", p_home_odds=1.50, p_away_odds=6.0, draw_odds=4.0
    )
    _seed_discovery_and_close(cache, [ev])

    rec = make_record("M_ARG_FRA", "Argentina", "France", _MATCH_DATE, 1, 0)
    out = _call([rec], cache)

    p_home, _p_draw, p_away = out["M_ARG_FRA"]
    assert p_home > p_away, "Argentina (record HOME == event HOME) should carry the larger prob"


# --------------------------------------------------------------------------- alias resolution


def test_alias_resolution_united_states_vs_usa(cache, monkeypatch) -> None:
    """A bookmaker 'United States' label resolves to a martj42 'USA' record via the alias map."""
    monkeypatch.setenv("NETWORK_DISABLED", "1")
    ev = _h2h_totals_event(
        "e1", home="United States", away="Netherlands", p_home_odds=2.5, p_away_odds=2.7, draw_odds=3.2
    )
    _seed_discovery_and_close(cache, [ev])

    rec = make_record("M_USA_NED", "USA", "Netherlands", _MATCH_DATE, 1, 3)  # martj42 uses "USA"
    out = _call([rec], cache)

    assert "M_USA_NED" in out
    assert abs(sum(out["M_USA_NED"]) - 1.0) < 1e-9


# --------------------------------------------------------------------------- coverage honesty


def test_unresolvable_match_is_skipped_and_coverage_honest(cache, monkeypatch) -> None:
    """A record whose teams are nowhere in the snapshot is skipped (not crashed); coverage is partial."""
    monkeypatch.setenv("NETWORK_DISABLED", "1")
    ev = _h2h_totals_event(
        "e1", home="Argentina", away="France", p_home_odds=2.4, p_away_odds=3.0, draw_odds=3.1
    )
    _seed_discovery_and_close(cache, [ev])

    covered = make_record("M_ARG_FRA", "Argentina", "France", _MATCH_DATE, 3, 3)
    missing = make_record("M_BRA_GER", "Brazil", "Germany", _MATCH_DATE, 7, 1)  # not in the snapshot
    out = _call([covered, missing], cache)

    assert set(out) == {"M_ARG_FRA"}
    assert "M_BRA_GER" not in out


# --------------------------------------------------------------------------- PRE-KICKOFF / NO LEAKAGE


def test_closing_snapshot_instant_is_strictly_before_kickoff(cache, monkeypatch) -> None:
    """The CLOSING snapshot the code requests must be strictly BEFORE the event's commence_time.

    We seed ONLY the discovery + the 13:00Z closing snapshot. If the code requested any instant ≥
    kickoff (15:00Z), the closing fetch would miss the cache and (under NETWORK_DISABLED) raise — so a
    successful result proves it requested the pre-kickoff 13:00Z instant.
    """
    monkeypatch.setenv("NETWORK_DISABLED", "1")
    ev = _h2h_totals_event(
        "e1", home="Argentina", away="France", p_home_odds=2.4, p_away_odds=3.0, draw_odds=3.1
    )
    _seed_discovery_and_close(cache, [ev])

    rec = make_record("M_ARG_FRA", "Argentina", "France", _MATCH_DATE, 3, 3)
    out = _call([rec], cache)
    assert "M_ARG_FRA" in out  # resolved from the 13:00Z (pre-kickoff) closing snapshot

    # sanity: the documented closing instant is indeed before kickoff
    assert datetime.fromisoformat(_CLOSING_ISO.replace("Z", "+00:00")) < datetime.fromisoformat(
        _COMMENCE_ISO.replace("Z", "+00:00")
    )


def test_negative_lead_minutes_after_kickoff_raises_leakage(cache, monkeypatch) -> None:
    """A negative lead (snapshot AFTER kickoff) trips the MarketLeakageError tripwire BEFORE fetching."""
    from scorito_backtest.errors import MarketLeakageError

    monkeypatch.setenv("NETWORK_DISABLED", "1")
    ev = _h2h_totals_event(
        "e1", home="Argentina", away="France", p_home_odds=2.4, p_away_odds=3.0, draw_odds=3.1
    )
    # seed discovery (so the kickoff can be read) + a post-kickoff instant the guard must reject anyway
    _seed(cache, _DISCOVERY_ISO, [ev])
    post = (datetime.fromisoformat(_COMMENCE_ISO.replace("Z", "+00:00")) + timedelta(minutes=30)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    _seed(cache, post, [ev])

    rec = make_record("M_ARG_FRA", "Argentina", "France", _MATCH_DATE, 3, 3)
    # lead_minutes=-30 => requested snapshot is commence+30m (AFTER kickoff) => must raise
    with pytest.raises(MarketLeakageError):
        _call([rec], cache, lead_minutes=-30)


def test_late_discovery_hour_refused_as_leakage(cache, monkeypatch) -> None:
    """A discovery hour at/after the earliest-kickoff bound is refused (it would be a post-result read)."""
    from scorito_backtest.errors import MarketLeakageError

    monkeypatch.setenv("NETWORK_DISABLED", "1")
    rec = make_record("M_ARG_FRA", "Argentina", "France", _MATCH_DATE, 3, 3)
    with pytest.raises(MarketLeakageError):
        _call([rec], cache, discovery_hour_utc=23)  # 23:00Z is post-result for all kickoffs


# --------------------------------------------------------------------------- credit de-dup (shared instant)


def test_simultaneous_matches_share_one_closing_fetch(cache, monkeypatch) -> None:
    """Two matches with the SAME commence_time resolve to one closing instant => one cached fetch.

    Both events share commence 15:00Z, so both map to the 13:00Z closing snapshot. We seed it once; if
    the code requested two distinct instants it would miss the cache and raise under NETWORK_DISABLED.
    """
    monkeypatch.setenv("NETWORK_DISABLED", "1")
    ev1 = _h2h_totals_event(
        "e1", home="Argentina", away="France", p_home_odds=2.4, p_away_odds=3.0, draw_odds=3.1
    )
    ev2 = _h2h_totals_event(
        "e2", home="Brazil", away="Germany", p_home_odds=2.0, p_away_odds=3.6, draw_odds=3.3
    )
    _seed_discovery_and_close(cache, [ev1, ev2])

    recs = [
        make_record("M_ARG_FRA", "Argentina", "France", _MATCH_DATE, 1, 0),
        make_record("M_BRA_GER", "Brazil", "Germany", _MATCH_DATE, 2, 1),
    ]
    out = _call(recs, cache)
    assert set(out) == {"M_ARG_FRA", "M_BRA_GER"}
