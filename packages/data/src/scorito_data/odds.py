"""The Odds API client (paid tier; historical odds enabled).

- sport key: soccer_fifa_world_cup (live WC2026); past tournaments pass their own ``sport_key``.
- region: eu (Pinnacle is EU); markets: h2h_3_way + totals (+ player_goal_scorer_anytime for WP4)
- credit cost: LIVE = markets x regions per call; HISTORICAL = 10 x markets x regions per call (the
  /v4/historical endpoint costs 10x). A HARD budget guard raises OddsBudgetExceededError BEFORE any
  HTTP request when a call would exceed settings.odds_api_credit_budget.
- cache is WRITE-ONCE (a recorded snapshot is never re-fetched -> protects credits). Historical
  snapshots replay from cache at ZERO credits.
- NO correct-score / exact-score market is ever requested (it does not exist; scorelines are modeled
  downstream from 1X2 + O/U).
- the LIVE bulk path (``fetch_odds``) REFUSES ``historical=True`` and directs callers to
  ``fetch_historical_odds`` (so the live path can never accidentally 10x-charge).

Maps each event in the response -> one OddsSnapshot(match_id=event_id, region, quotes=[OddsQuote...]).
The historical endpoint wraps the event list in ``{"timestamp": ..., "data": [<event>, ...]}``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from scorito_contracts import MarketKey, OddsQuote, OddsSnapshot, Region

from .cache import ParquetCache, cache_key
from .dependencies import get_logger, network_disabled, settings
from .errors import NetworkDisabledError, OddsBudgetExceededError, UpstreamSchemaError

log = get_logger(__name__)

API_BASE = "https://api.the-odds-api.com/v4"
SPORT_KEY = "soccer_fifa_world_cup"
# Tournament-WINNER futures are a SEPARATE Odds API "sport" (the match sport refuses markets=outrights
# with INVALID_MARKET_COMBO). Verified live 2026-06-09 against /v4/sports (active=True).
WINNER_SPORT_KEY = "soccer_fifa_world_cup_winner"

# The Odds API only accepts the key as the `apiKey` query param (no header auth), so it ends up in
# the request URL. httpx puts that full URL into HTTPStatusError/HTTPError messages, so we redact
# the key from anything we log OR raise. NEVER log a raw request URL with query params.
_APIKEY_RE = re.compile(r"(apiKey=)[^&\s\"']+", re.IGNORECASE)


def _redact(text: str, api_key: str = "") -> str:
    """Strip the apiKey query param (and any literal occurrence of the key) from a string."""
    out = _APIKEY_RE.sub(r"\1REDACTED", text)
    if api_key:
        out = out.replace(api_key, "REDACTED")
    return out

# Markets WP1 is allowed to request. Correct/exact-score is deliberately absent.
ALLOWED_MARKETS: frozenset[str] = frozenset(
    {
        MarketKey.H2H,
        MarketKey.H2H_3WAY,
        MarketKey.TOTALS,
        MarketKey.SCORER_ANYTIME,
        MarketKey.OUTRIGHTS,  # tournament-winner futures (one event, outcomes = teams)
    }
)
# Any market key that smells like an exact/correct-score market is forbidden.
_FORBIDDEN_SUBSTRINGS = ("correct_score", "exact_score", "score_exact")


class OddsBudget:
    """Credit counter + hard guard. cost = markets x regions. Never lets cumulative spend exceed cap."""

    def __init__(self, budget: int | None = None, *, spent: int = 0) -> None:
        self._budget = settings().odds_api_credit_budget if budget is None else budget
        self._spent = spent

    @staticmethod
    def cost(*, markets: int, regions: int, historical: bool = False) -> int:
        """Credits for one call: markets x regions (live) or 10 x markets x regions (historical).

        The /v4/historical endpoint costs 10x per The Odds API pricing. Live callers keep the default
        (``historical=False``) so existing budget math is unchanged.
        """
        if markets <= 0 or regions <= 0:
            raise ValueError("markets and regions must be >= 1")
        return (10 if historical else 1) * markets * regions

    def check(self, credits: int) -> None:
        """Raise OddsBudgetExceededError (charging nothing) if `credits` would overflow the budget."""
        if credits < 0:
            raise ValueError("credits must be >= 0")
        if self._spent + credits > self._budget:
            raise OddsBudgetExceededError(
                f"Odds call needs {credits} credits but only {self.remaining} of {self._budget} remain "
                f"(spent={self._spent}). Refusing the request (no HTTP performed)."
            )

    def reserve(self, credits: int) -> None:
        """Charge `credits` after a successful call; raises (charging nothing) if it would overflow."""
        self.check(credits)
        self._spent += credits

    @property
    def spent(self) -> int:
        return self._spent

    @property
    def remaining(self) -> int:
        return self._budget - self._spent

    @property
    def budget(self) -> int:
        return self._budget


def _validate_markets(markets: list[MarketKey]) -> None:
    if not markets:
        raise ValueError("at least one market is required")
    for m in markets:
        if m not in ALLOWED_MARKETS:
            raise ValueError(f"Market {m!r} is not allowed by WP1 (allowed: {sorted(ALLOWED_MARKETS)}).")
        low = str(m).lower()
        if any(bad in low for bad in _FORBIDDEN_SUBSTRINGS):
            raise ValueError(f"Refusing correct/exact-score market {m!r} (no such Odds API market).")


def map_event_to_snapshot(event: Mapping[str, Any], region: Region) -> OddsSnapshot:
    """One Odds API event JSON -> one OddsSnapshot (one OddsQuote per market x bookmaker)."""
    event_id = event.get("id")
    if not event_id:
        raise UpstreamSchemaError("Odds API event missing 'id'.")
    quotes: list[OddsQuote] = []
    for book in event.get("bookmakers", []):
        bk = book.get("key") or book.get("title") or "unknown"
        for market in book.get("markets", []):
            mkey = market.get("key")
            if not mkey:
                continue
            outcomes: dict[str, float] = {}
            qpoint: float | None = None
            for oc in market.get("outcomes", []):
                name = oc.get("name")
                price = oc.get("price")
                if name is None or price is None:
                    continue
                # totals carry a 'point' (e.g. 2.5) shared by Over/Under; keep the line on the quote
                # (OddsQuote.point) and use CANONICAL labels ("Over"/"Under", team names, "Draw").
                pt = oc.get("point")
                if pt is not None:
                    qpoint = float(pt)
                outcomes[str(name)] = float(price)
            if outcomes:
                quotes.append(
                    OddsQuote(market=str(mkey), bookmaker=str(bk), outcomes=outcomes, point=qpoint)
                )
    ct = event.get("commence_time")
    commence: datetime | None = None
    if ct:
        try:
            commence = datetime.fromisoformat(str(ct).replace("Z", "+00:00"))
        except ValueError:
            commence = None
    home = event.get("home_team")
    away = event.get("away_team")
    return OddsSnapshot(
        match_id=str(event_id),
        pulled_at_utc=datetime.now(UTC),
        region=str(region),
        quotes=tuple(quotes),
        home_team=str(home) if home else None,
        away_team=str(away) if away else None,
        commence_time=commence,
    )


def _parse_response(raw_bytes: bytes, region: Region) -> list[OddsSnapshot]:
    data = json.loads(raw_bytes)
    if not isinstance(data, list):
        raise UpstreamSchemaError(f"Odds API response is not a list of events (got {type(data).__name__}).")
    return [map_event_to_snapshot(ev, region) for ev in data]


@dataclass(frozen=True)
class HistoricalSnapshot:
    """The de-wrapped /v4/historical payload: the snapshot timestamp + its event-level OddsSnapshots.

    ``timestamp`` is the actual snapshot the API returned (the closest available at/just before the
    requested ``date``); ``snapshots`` is one OddsSnapshot per event in the wrapper's ``data`` list.
    ``commence_times`` maps each event id -> its ISO8601 ``commence_time`` (the match kickoff). The
    backtest market baseline needs the kickoff to take a STRICTLY pre-kickoff snapshot (WP7 §4); since
    the frozen ``OddsSnapshot`` contract deliberately drops ``commence_time``, we surface it here as a
    side map rather than mutating the contract.
    """

    timestamp: str | None
    snapshots: list[OddsSnapshot]
    commence_times: dict[str, str] = field(default_factory=dict)


def parse_historical_snapshot(raw_bytes: bytes, region: Region) -> HistoricalSnapshot:
    """Unwrap a /v4/historical response ``{"timestamp", "data": [<event>, ...]}`` -> snapshots.

    The historical endpoint wraps the SAME event shape as the live endpoint in an outer object. We
    reuse :func:`map_event_to_snapshot` per event, surface the wrapper ``timestamp`` (the real snapshot
    instant) AND a ``commence_times`` side map (event id -> kickoff). Raises
    :class:`UpstreamSchemaError` if ``data`` is missing or not a list.
    """
    payload = json.loads(raw_bytes)
    if not isinstance(payload, Mapping):
        raise UpstreamSchemaError(
            f"Historical odds response is not an object (got {type(payload).__name__})."
        )
    data = payload.get("data")
    if not isinstance(data, list):
        raise UpstreamSchemaError(
            "Historical odds response is missing a 'data' list "
            f"(got {type(data).__name__} for 'data')."
        )
    snapshots = [map_event_to_snapshot(ev, region) for ev in data]
    commence_times: dict[str, str] = {}
    for ev in data:
        ev_id = ev.get("id")
        ct = ev.get("commence_time")
        if ev_id and ct:
            commence_times[str(ev_id)] = str(ct)
    return HistoricalSnapshot(
        timestamp=payload.get("timestamp"), snapshots=snapshots, commence_times=commence_times
    )


async def _safe_get(url: str, params: Mapping[str, Any], api_key: str):  # type: ignore[no-untyped-def]
    """GET with the apiKey in `params`; redact the key from any raised exception message.

    Returns the httpx.Response. The caller decides how to treat status codes. We never log the
    request URL (it carries the key); errors are scrubbed before propagating.
    """
    import httpx

    transport = httpx.AsyncHTTPTransport(retries=3)
    try:
        async with httpx.AsyncClient(timeout=60.0, transport=transport) as client:
            return await client.get(url, params=params)
    except httpx.HTTPError as exc:
        raise UpstreamSchemaError(
            f"Odds API request failed: {_redact(str(exc), api_key)}"
        ) from None


async def fetch_odds(
    *,
    markets: list[MarketKey],
    regions: list[Region],
    as_of: date | None = None,
    budget: OddsBudget,
    cache: ParquetCache | None = None,
    historical: bool = False,
) -> list[OddsSnapshot]:
    """Fetch live WC2026 odds (cache-first, write-once). Charges budget only on a real HTTP call."""
    if historical:
        # The LIVE bulk path must NEVER reach the 10x /v4/historical endpoint (it would silently
        # 10x-charge against a budget sized for live calls). Route the caller to the dedicated
        # per-snapshot historical fetcher, which prices + caches the 10x cost explicitly.
        raise ValueError(
            "fetch_odds(historical=True) is not supported: the live bulk path must not hit the 10x "
            "/v4/historical endpoint. Use fetch_historical_odds(sport_key=..., snapshot_iso=...) "
            "instead (it prices the 10x cost and caches write-once)."
        )
    _validate_markets(markets)
    as_of = as_of or datetime.now(UTC).date()
    cache = cache or ParquetCache()

    params_for_key = {
        "sport": SPORT_KEY,
        "markets": sorted(str(m) for m in markets),
        "regions": sorted(str(r) for r in regions),
    }
    key = cache_key("odds_fifa", params_for_key, as_of)

    # cache hit => zero credits, no HTTP (write-once snapshot replay)
    entry = cache.get(key)
    if entry is not None:
        log.info("odds.cache_hit", key=key, credits=0)
        return _parse_response(entry.raw_bytes(), regions[0])

    credits = OddsBudget.cost(markets=len(markets), regions=len(regions))

    # HARD budget guard is the FIRST gate: an over-budget call raises (charging nothing) before we
    # even consider the network — so it never performs HTTP regardless of NETWORK_DISABLED. The actual
    # charge (reserve) happens only after a successful fetch below, so a network-disabled miss spends 0.
    budget.check(credits)

    if network_disabled():
        raise NetworkDisabledError(
            f"Odds cache miss for {key} and NETWORK_DISABLED is set (no live call permitted)."
        )

    api_key = settings().odds_api_key
    if not api_key:
        raise UpstreamSchemaError("ODDS_API_KEY is not set; cannot perform a live odds call.")

    url = f"{API_BASE}/sports/{SPORT_KEY}/odds"
    q = {
        "apiKey": api_key,
        "regions": ",".join(str(r) for r in regions),
        "markets": ",".join(str(m) for m in markets),
        "oddsFormat": "decimal",
    }
    # NOTE: never log the full URL (it carries apiKey) — log path/markets/regions/credits only.
    log.info(
        "odds.fetch",
        path=f"/sports/{SPORT_KEY}/odds",
        markets=q["markets"],
        regions=q["regions"],
        credits=credits,
    )
    resp = await _safe_get(url, q, api_key)
    if resp.status_code >= 400:
        raise UpstreamSchemaError(
            f"Odds API returned {resp.status_code}: {_redact(resp.text, api_key)[:300]}"
        )
    raw = resp.content
    remaining_header = resp.headers.get("x-requests-remaining")
    used_header = resp.headers.get("x-requests-used")

    # commit the credit charge only now that the call succeeded
    budget.reserve(credits)

    cache.put_raw(
        key,
        raw,
        {
            "credits_spent": credits,
            "as_of": as_of.isoformat(),
            "markets": q["markets"],
            "regions": q["regions"],
            "x_requests_remaining": remaining_header,
            "x_requests_used": used_header,
        },
        ext="json",
        write_once=True,  # never overwrite a recorded snapshot (credit protection)
    )
    log.info(
        "odds.fetched",
        credits=credits,
        budget_remaining=budget.remaining,
        api_remaining=remaining_header,
    )
    return _parse_response(raw, regions[0])


# ----------------------------------------------------- tournament-winner outright futures
#
# The outrights market (markets=outrights) is the de-vigged source of truth for P(champion)
# (ADR-0003: the market is primary). The response is a LIST of events; for a tournament winner it is
# typically ONE event whose `outcomes` array lists EVERY team (name=team, price=decimal winner odds),
# and the event is usually MISSING home_team/away_team (it is not a single match). We code defensively
# against BOTH shapes — "one event many outcomes" AND "many events" — and aggregate across every
# event + every bookmaker that posts an `outrights` market, taking the MEDIAN decimal odds per team
# (robust to a single sharp/stale book). Cost = markets x regions = 1 credit (NOT historical).


def parse_outright_futures(raw_bytes: bytes) -> dict[str, float]:
    """Parse an Odds API ``markets=outrights`` response -> ``{team_label: median decimal odds}``.

    The response is a list of events; each event's ``bookmakers[].markets[]`` may carry an
    ``outrights`` market whose ``outcomes`` are ``{name: <team>, price: <decimal odds>}``. We collect
    every (team, price) pair across ALL events and ALL bookmakers and return the MEDIAN price per team
    (deduping a team that a book lists more than once / appears in multiple events). Team labels are the
    bookmaker spellings — name-joining to martj42_name is the caller's (orchestration) job.

    Raises :class:`UpstreamSchemaError` if the payload is not a list or contains no ``outrights``
    market at all (so a wrong-market response can never silently yield an empty futures dict).
    """
    import statistics

    data = json.loads(raw_bytes)
    if not isinstance(data, list):
        raise UpstreamSchemaError(
            f"Outrights response is not a list of events (got {type(data).__name__})."
        )
    prices_by_team: dict[str, list[float]] = {}
    saw_outrights_market = False
    for event in data:
        if not isinstance(event, Mapping):
            continue
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                if market.get("key") != str(MarketKey.OUTRIGHTS):
                    continue
                saw_outrights_market = True
                for oc in market.get("outcomes", []):
                    name = oc.get("name")
                    price = oc.get("price")
                    if name is None or price is None:
                        continue
                    try:
                        p = float(price)
                    except (TypeError, ValueError):
                        continue
                    if p <= 1.0:  # decimal odds for a real outcome are always > 1
                        continue
                    prices_by_team.setdefault(str(name), []).append(p)
    if not saw_outrights_market:
        raise UpstreamSchemaError(
            "Outrights response carried no 'outrights' market in any event/bookmaker "
            "(unexpected shape — refusing to return an empty futures dict)."
        )
    if not prices_by_team:
        raise UpstreamSchemaError(
            "Outrights market present but produced no usable team odds (all prices missing/invalid)."
        )
    return {team: float(statistics.median(prices)) for team, prices in prices_by_team.items()}


async def fetch_outright_futures(
    *,
    sport_key: str = WINNER_SPORT_KEY,
    regions: list[Region] | None = None,
    budget: OddsBudget,
    cache: ParquetCache | None = None,
    as_of: date | None = None,
) -> dict[str, float]:
    """Fetch tournament-winner outright futures (cache-first, write-once) -> ``{team: decimal odds}``.

    GET /v4/sports/{sport}/odds?regions=eu&markets=outrights&oddsFormat=decimal — the response is a
    list of events whose ``outrights`` outcomes are the teams with decimal winner odds. Returns the
    bookmaker-spelled ``{team_label: median decimal odds}`` map (de-vig + name-join happen downstream).

    Credit discipline (identical to ``fetch_odds``): cost = markets x regions = 1 credit (eu, NOT
    historical); a cache hit replays at ZERO credits; ``budget.check`` runs BEFORE any network
    consideration (an over-budget call raises charging nothing, regardless of NETWORK_DISABLED);
    ``budget.reserve`` is committed ONLY after a 2xx (so a network-disabled miss spends 0); the apiKey
    is a query param only and redacted from every log/exception; the cache is WRITE-ONCE.
    """
    regions = regions or [Region.EU]
    as_of = as_of or datetime.now(UTC).date()
    cache = cache or ParquetCache()

    params_for_key = {
        "sport": sport_key,
        "markets": [str(MarketKey.OUTRIGHTS)],
        "regions": sorted(str(r) for r in regions),
    }
    key = cache_key("odds_outrights", params_for_key, as_of)

    # cache hit => zero credits, no HTTP (write-once snapshot replay)
    entry = cache.get(key)
    if entry is not None:
        log.info("odds.outrights.cache_hit", key=key, credits=0)
        return parse_outright_futures(entry.raw_bytes())

    credits = OddsBudget.cost(markets=1, regions=len(regions))  # 1 market x regions

    # HARD budget guard FIRST: an over-budget call raises (charging nothing) before any network. The
    # actual charge (reserve) happens only after a successful fetch, so a network-disabled miss = 0.
    budget.check(credits)

    if network_disabled():
        raise NetworkDisabledError(
            f"Outrights cache miss for {key} and NETWORK_DISABLED is set (no live call permitted)."
        )

    api_key = settings().odds_api_key
    if not api_key:
        raise UpstreamSchemaError("ODDS_API_KEY is not set; cannot perform a live outrights call.")

    url = f"{API_BASE}/sports/{sport_key}/odds"
    q = {
        "apiKey": api_key,
        "regions": ",".join(str(r) for r in regions),
        "markets": str(MarketKey.OUTRIGHTS),
        "oddsFormat": "decimal",
    }
    # NOTE: never log the full URL (it carries apiKey) — log path/markets/regions/credits only.
    log.info(
        "odds.outrights.fetch",
        path=f"/sports/{sport_key}/odds",
        markets=q["markets"],
        regions=q["regions"],
        credits=credits,
    )
    resp = await _safe_get(url, q, api_key)
    if resp.status_code >= 400:
        raise UpstreamSchemaError(
            f"Outrights API returned {resp.status_code}: {_redact(resp.text, api_key)[:300]}"
        )
    raw = resp.content
    remaining_header = resp.headers.get("x-requests-remaining")
    used_header = resp.headers.get("x-requests-used")

    futures = parse_outright_futures(raw)  # validate BEFORE committing the charge / cache write

    # commit the credit charge only now that the call succeeded + parsed
    budget.reserve(credits)

    cache.put_raw(
        key,
        raw,
        {
            "credits_spent": credits,
            "as_of": as_of.isoformat(),
            "sport": sport_key,
            "markets": [str(MarketKey.OUTRIGHTS)],
            "regions": q["regions"],
            "x_requests_remaining": remaining_header,
            "x_requests_used": used_header,
        },
        ext="json",
        write_once=True,  # never overwrite a recorded outrights snapshot (credit protection)
    )
    log.info(
        "odds.outrights.fetched",
        credits=credits,
        budget_remaining=budget.remaining,
        api_remaining=remaining_header,
        n_teams=len(futures),
    )
    return futures


def _snapshot_date(snapshot_iso: str) -> date:
    """Parse the calendar date out of an ISO8601 snapshot string (the cache ``as_of`` component).

    Accepts a trailing ``Z`` (UTC). Raises a clear ValueError on a malformed timestamp rather than
    silently mis-keying the write-once cache.
    """
    try:
        return datetime.fromisoformat(snapshot_iso.replace("Z", "+00:00")).date()
    except ValueError as exc:
        raise ValueError(f"snapshot_iso is not a valid ISO8601 timestamp: {snapshot_iso!r}") from exc


async def fetch_historical_snapshot(
    *,
    sport_key: str,
    snapshot_iso: str,
    markets: list[MarketKey],
    regions: list[Region],
    budget: OddsBudget,
    cache: ParquetCache | None = None,
) -> HistoricalSnapshot:
    """Fetch ONE historical odds snapshot at/just before ``snapshot_iso`` (cache-first, write-once).

    GET /v4/historical/sports/{sport}/odds?date=<ISO8601 UTC>&regions=...&markets=...  The response is
    a wrapper ``{"timestamp", "data": [<event>, ...]}``; we de-wrap it via
    :func:`parse_historical_snapshot` and return the full :class:`HistoricalSnapshot` (the wrapper
    timestamp, one OddsSnapshot per event, AND the ``commence_times`` side map the backtest needs to
    take a STRICTLY pre-kickoff snapshot).

    Credit discipline (10x cost):
      * cache hit => ZERO credits, NO HTTP (write-once replay).
      * ``budget.check(credits)`` runs BEFORE any network consideration; an over-budget call raises
        (charging nothing) regardless of NETWORK_DISABLED.
      * ``budget.reserve(credits)`` is committed ONLY after a 2xx, so a network-disabled miss spends 0.
      * the apiKey is passed only as a query param and redacted from every log/exception; the full URL
        is never logged.
    """
    _validate_markets(markets)
    cache = cache or ParquetCache()
    as_of = _snapshot_date(snapshot_iso)

    params_for_key = {
        "sport": sport_key,
        "markets": sorted(str(m) for m in markets),
        "regions": sorted(str(r) for r in regions),
        "date": snapshot_iso,
    }
    key = cache_key("odds_hist", params_for_key, as_of)

    # cache hit => zero credits, no HTTP (write-once snapshot replay)
    entry = cache.get(key)
    if entry is not None:
        log.info("odds.hist.cache_hit", key=key, credits=0, snapshot=snapshot_iso)
        return parse_historical_snapshot(entry.raw_bytes(), regions[0])

    credits = OddsBudget.cost(markets=len(markets), regions=len(regions), historical=True)

    # HARD budget guard FIRST: an over-budget call raises (charging nothing) before any network. The
    # actual charge (reserve) happens only after a successful fetch, so a network-disabled miss = 0.
    budget.check(credits)

    if network_disabled():
        raise NetworkDisabledError(
            f"Historical odds cache miss for {key} and NETWORK_DISABLED is set (no live call permitted)."
        )

    api_key = settings().odds_api_key
    if not api_key:
        raise UpstreamSchemaError("ODDS_API_KEY is not set; cannot perform a live historical odds call.")

    url = f"{API_BASE}/historical/sports/{sport_key}/odds"
    q = {
        "apiKey": api_key,
        "regions": ",".join(str(r) for r in regions),
        "markets": ",".join(str(m) for m in markets),
        "oddsFormat": "decimal",
        "date": snapshot_iso,
    }
    # NOTE: never log the full URL (it carries apiKey) — log path/markets/regions/credits/date only.
    log.info(
        "odds.hist.fetch",
        path=f"/historical/sports/{sport_key}/odds",
        markets=q["markets"],
        regions=q["regions"],
        date=snapshot_iso,
        credits=credits,
    )
    resp = await _safe_get(url, q, api_key)
    if resp.status_code >= 400:
        raise UpstreamSchemaError(
            f"Historical odds API returned {resp.status_code}: {_redact(resp.text, api_key)[:300]}"
        )
    raw = resp.content
    remaining_header = resp.headers.get("x-requests-remaining")
    used_header = resp.headers.get("x-requests-used")

    parsed = parse_historical_snapshot(raw, regions[0])

    # commit the credit charge only now that the call succeeded
    budget.reserve(credits)

    cache.put_raw(
        key,
        raw,
        {
            "credits_spent": credits,
            "as_of": as_of.isoformat(),
            "sport": sport_key,
            "date": snapshot_iso,
            "snapshot_timestamp": parsed.timestamp,
            "markets": q["markets"],
            "regions": q["regions"],
            "x_requests_remaining": remaining_header,
            "x_requests_used": used_header,
        },
        ext="json",
        write_once=True,  # never overwrite a recorded historical snapshot (credit protection)
    )
    log.info(
        "odds.hist.fetched",
        credits=credits,
        budget_remaining=budget.remaining,
        api_remaining=remaining_header,
        snapshot_timestamp=parsed.timestamp,
        n_events=len(parsed.snapshots),
    )
    return parsed


async def fetch_historical_odds(
    *,
    sport_key: str,
    snapshot_iso: str,
    markets: list[MarketKey],
    regions: list[Region],
    budget: OddsBudget,
    cache: ParquetCache | None = None,
) -> list[OddsSnapshot]:
    """Thin wrapper over :func:`fetch_historical_snapshot` returning just the OddsSnapshots.

    Kept for callers that don't need the kickoff side map. Identical credit / cache / redaction
    discipline (it delegates).
    """
    parsed = await fetch_historical_snapshot(
        sport_key=sport_key,
        snapshot_iso=snapshot_iso,
        markets=markets,
        regions=regions,
        budget=budget,
        cache=cache,
    )
    return parsed.snapshots


# ----------------------------------------------------- event-level scorer odds (WP4)


def map_scorer_event_to_snapshot(event: Mapping[str, Any], region: Region) -> OddsSnapshot:
    """One event-odds JSON (player_goal_scorer_anytime) -> OddsSnapshot.

    Anytime-scorer markets list each player as an outcome with name='Yes',
    description='<player display>', price=<YES decimal odds> (no 'No' leg — WP4 handles that).
    We map to one OddsQuote per bookmaker: outcomes = {player_display: yes_decimal_odds}.
    """
    event_id = event.get("id")
    if not event_id:
        raise UpstreamSchemaError("Scorer-odds event missing 'id'.")
    quotes: list[OddsQuote] = []
    for book in event.get("bookmakers", []):
        bk = book.get("key") or book.get("title") or "unknown"
        for market in book.get("markets", []):
            if market.get("key") != str(MarketKey.SCORER_ANYTIME):
                continue
            outcomes: dict[str, float] = {}
            for oc in market.get("outcomes", []):
                # the player's display name is in `description`; `name` is the Yes/No side
                player = oc.get("description") or oc.get("participant")
                price = oc.get("price")
                side = str(oc.get("name", "")).strip().lower()
                if player is None or price is None:
                    continue
                # keep only the YES (anytime-to-score) leg; ignore any 'No' if a book lists one
                if side and side not in {"yes", ""}:
                    continue
                outcomes[str(player)] = float(price)
            if outcomes:
                quotes.append(
                    OddsQuote(
                        market=str(MarketKey.SCORER_ANYTIME),
                        bookmaker=str(bk),
                        outcomes=outcomes,
                        point=None,
                    )
                )
    return OddsSnapshot(
        match_id=str(event_id),
        pulled_at_utc=datetime.now(UTC),
        region=str(region),
        quotes=tuple(quotes),
    )


async def fetch_scorer_odds(
    event_ids: list[str],
    *,
    region: Region = Region.EU,
    as_of: date | None = None,
    budget: OddsBudget | None = None,
    cache: ParquetCache | None = None,
) -> list[OddsSnapshot]:
    """Per-event anytime-scorer odds (player props are event-level on The Odds API).

    GET /v4/sports/{sport}/events/{event_id}/odds?regions=eu&markets=player_goal_scorer_anytime
    Each event call costs markets*regions = 1 credit. Cache is WRITE-ONCE PER EVENT (re-runs do not
    re-burn ~72 credits). A per-event 404/422 is logged and skipped (it does not abort the batch).
    Budget is reserved only on a successful fetch; an over-budget event raises before its HTTP call.
    """
    as_of = as_of or datetime.now(UTC).date()
    cache = cache or ParquetCache()
    budget = budget or OddsBudget()

    snapshots: list[OddsSnapshot] = []
    for event_id in event_ids:
        params_for_key = {
            "sport": SPORT_KEY,
            "event": event_id,
            "markets": [str(MarketKey.SCORER_ANYTIME)],
            "regions": [str(region)],
        }
        key = cache_key("odds_scorer", params_for_key, as_of)

        # cache hit => zero credits, no HTTP (write-once per-event replay)
        entry = cache.get(key)
        if entry is not None:
            log.info("odds.scorer.cache_hit", event_id=event_id, credits=0)
            snapshots.append(map_scorer_event_to_snapshot(json.loads(entry.raw_bytes()), region))
            continue

        credits = OddsBudget.cost(markets=1, regions=1)  # 1 market x 1 region = 1 credit/event
        # HARD guard before any HTTP — raises (charging nothing) if this event would exceed budget.
        budget.check(credits)

        if network_disabled():
            raise NetworkDisabledError(
                f"Scorer-odds cache miss for event {event_id} (key={key}) and NETWORK_DISABLED is set."
            )

        api_key = settings().odds_api_key
        if not api_key:
            raise UpstreamSchemaError("ODDS_API_KEY is not set; cannot perform a live scorer-odds call.")

        url = f"{API_BASE}/sports/{SPORT_KEY}/events/{event_id}/odds"
        q = {
            "apiKey": api_key,
            "regions": str(region),
            "markets": str(MarketKey.SCORER_ANYTIME),
            "oddsFormat": "decimal",
        }
        log.info(
            "odds.scorer.fetch",
            path=f"/sports/{SPORT_KEY}/events/{event_id}/odds",
            regions=q["regions"],
            credits=credits,
        )
        resp = await _safe_get(url, q, api_key)
        # tolerate per-event failures (404 = event gone, 422 = no scorer market yet) — skip, don't crash
        if resp.status_code in (404, 422):
            log.info("odds.scorer.skip", event_id=event_id, status=resp.status_code)
            continue
        if resp.status_code >= 400:
            raise UpstreamSchemaError(
                f"Scorer-odds for event {event_id} returned {resp.status_code}: "
                f"{_redact(resp.text, api_key)[:300]}"
            )

        raw = resp.content
        remaining_header = resp.headers.get("x-requests-remaining")
        used_header = resp.headers.get("x-requests-used")

        # commit the credit charge only now that the call succeeded
        budget.reserve(credits)
        cache.put_raw(
            key,
            raw,
            {
                "credits_spent": credits,
                "as_of": as_of.isoformat(),
                "event": event_id,
                "markets": [str(MarketKey.SCORER_ANYTIME)],
                "regions": [str(region)],
                "x_requests_remaining": remaining_header,
                "x_requests_used": used_header,
            },
            ext="json",
            write_once=True,  # never overwrite a recorded per-event snapshot (credit protection)
        )
        log.info(
            "odds.scorer.fetched",
            event_id=event_id,
            credits=credits,
            budget_remaining=budget.remaining,
            api_remaining=remaining_header,
        )
        snapshots.append(map_scorer_event_to_snapshot(json.loads(raw), region))

    return snapshots
