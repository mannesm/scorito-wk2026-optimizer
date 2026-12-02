"""Understat ingest for the DATA-DRIVEN penalty / set-piece "threat" model.

Why Understat (and not FBref): FBref (sports-reference) returns 403 Forbidden to server traffic and
the ``soccerdata`` FBref reader is unusable here; ``soccerdata``'s Understat reader is ALSO broken
because Understat migrated its league pages to a JS SPA (the old server-rendered ``playersData`` /
``statData`` blobs are gone). Understat instead now exposes a small JSON API that the SPA calls — that
is what we hit directly via httpx. See the feasibility notes in the phase report.

Two endpoints, both cached HARD (idempotent, re-runs are free):

  1. ``POST /main/getPlayersStats/`` with ``{league, season}`` — the league master list. One record per
     player with ``goals``, ``npg`` (non-penalty goals), ``xG``, ``npxG``, ``shots``, ``assists``,
     ``key_passes``, ``time`` (minutes), ``position``, ``team_title``, ``id``. Penalty GOALS are
     derived as ``goals - npg`` (the dominant topscorer signal).

  2. ``GET /main/getPlayerData/<id>`` — per-player detail. ``groups.situation[season]`` splits a
     player's season into situations {OpenPlay, FromCorner, Penalty, SetPiece, DirectFreekick}, each
     with ``goals`` / ``shots`` / ``xG``. This is where SET-PIECE and DIRECT-FREE-KICK *goals* and
     penalty *attempts* (PKatt = Penalty.shots) come from.

Coverage: Understat carries the Big-5 only (ENG-Premier League, ESP-La Liga, ITA-Serie A,
GER-Bundesliga, FRA-Ligue 1). POR/NED are NOT available from this source — those squad players keep
null metrics (logged, never fabricated).

NOTE: Understat seasons are START YEAR — ``season="2025"`` == the 2025-2026 campaign.

All network is cache-first and respects ``NETWORK_DISABLED``. Parsing functions are PURE (offline-
tested with recorded fixtures); only the ``fetch_*`` functions touch the wire.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from .cache import ParquetCache, cache_key
from .dependencies import get_logger, network_disabled
from .errors import NetworkDisabledError, UnderstatError

log = get_logger(__name__)

BASE_URL = "https://understat.com"
PLAYERS_STATS_EP = "/main/getPlayersStats/"
PLAYER_DATA_EP = "/main/getPlayerData/"

# Understat league codes (what the API expects) keyed by the soccerdata-style league name we use
# externally. Big-5 ONLY — Understat has nothing else.
UNDERSTAT_LEAGUES: dict[str, str] = {
    "ENG-Premier League": "EPL",
    "ESP-La Liga": "La_liga",
    "ITA-Serie A": "Serie_A",
    "GER-Bundesliga": "Bundesliga",
    "FRA-Ligue 1": "Ligue_1",
}

# The set-piece / dead-ball situations we care about (vs OpenPlay). Keys are Understat's exact tokens.
SITUATIONS = ("OpenPlay", "FromCorner", "Penalty", "SetPiece", "DirectFreekick")

# columns of the parsed per-player league frame
_STATS_COLS = [
    "understat_id",
    "player_name",
    "team_title",
    "position",
    "games",
    "minutes",
    "goals",
    "npg",
    "pen_goals",
    "assists",
    "shots",
    "key_passes",
    "xg",
    "npxg",
    "xa",
    "league",
    "season",
]

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "X-Requested-With": "XMLHttpRequest",
}


# --------------------------------------------------------------------------- types


@dataclass(frozen=True)
class SituationGoals:
    """One player's dead-ball/set-piece GOAL profile for a single season (from getPlayerData).

    ``pkatt`` is Penalty.shots (penalties attempted); ``pen_goals`` is Penalty.goals. ``fk_goals`` is
    DirectFreekick.goals; ``setpiece_goals`` aggregates SetPiece + FromCorner goals (open set-piece
    finishes — headers/volleys off corners and indirect free-kicks).
    """

    understat_id: str
    season: str
    pen_goals: int
    pkatt: int
    fk_goals: int
    fk_shots: int
    setpiece_goals: int
    setpiece_shots: int


# --------------------------------------------------------------------------- pure parsing


def _to_int(v: Any) -> int:
    """Understat returns numerics as strings; floats-as-strings are floored to int for counts."""
    if v is None or v == "":
        return 0
    return int(float(v))


def _to_float(v: Any) -> float:
    if v is None or v == "":
        return 0.0
    return float(v)


def _primary_position(code: str) -> str:
    """Map Understat position code (e.g. 'F M S', 'D S', 'GK') -> a GK/DEF/MID/ATT class.

    Understat lists every slot a player occupied plus 'S' (substitute). We take the most attacking
    real position present as the primary class (F>M>D>GK) — a weak disambiguator for the crosswalk,
    never authoritative. Returns '' if unknown.
    """
    tokens = {t for t in code.replace(",", " ").split() if t and t != "S"}
    if "F" in tokens:
        return "ATT"
    if "M" in tokens:
        return "MID"
    if "D" in tokens:
        return "DEF"
    if "GK" in tokens:
        return "GK"
    return ""


def parse_player_stats(payload: Mapping[str, Any], *, league: str, season: str) -> pd.DataFrame:
    """PURE: a getPlayersStats JSON payload -> one row per player (``_STATS_COLS`` schema).

    Raises UnderstatError on an error envelope or a missing ``players`` list (no silent empties).
    Penalty goals are derived (goals - npg), clamped at 0.
    """
    if not isinstance(payload, Mapping):
        raise UnderstatError(f"getPlayersStats payload is not a JSON object ({type(payload).__name__}).")
    if "error" in payload:
        raise UnderstatError(f"getPlayersStats returned an error envelope: {payload['error']!r}")
    players = payload.get("players")
    if not isinstance(players, list):
        raise UnderstatError(
            "getPlayersStats payload missing a 'players' list "
            f"(keys: {sorted(payload.keys())})."
        )

    rows: list[dict[str, Any]] = []
    for p in players:
        if not isinstance(p, dict) or "id" not in p or "player_name" not in p:
            raise UnderstatError(f"getPlayersStats player record malformed: {str(p)[:200]}")
        goals = _to_int(p.get("goals"))
        npg = _to_int(p.get("npg"))
        pen_goals = max(0, goals - npg)
        rows.append(
            {
                "understat_id": str(p["id"]),
                "player_name": str(p["player_name"]),
                "team_title": str(p.get("team_title", "")),
                "position": _primary_position(str(p.get("position", ""))),
                "games": _to_int(p.get("games")),
                "minutes": _to_int(p.get("time")),
                "goals": goals,
                "npg": npg,
                "pen_goals": pen_goals,
                "assists": _to_int(p.get("assists")),
                "shots": _to_int(p.get("shots")),
                "key_passes": _to_int(p.get("key_passes")),
                "xg": _to_float(p.get("xG")),
                "npxg": _to_float(p.get("npxG")),
                "xa": _to_float(p.get("xA")),
                "league": league,
                "season": season,
            }
        )
    df = pd.DataFrame(rows)
    return df.reindex(columns=_STATS_COLS)


def parse_player_situation(
    payload: Mapping[str, Any], understat_id: str, *, season: str
) -> SituationGoals:
    """PURE: a getPlayerData JSON payload -> SituationGoals for ``season``.

    Understat's ``groups.situation`` is ``{season: {SituationName: record}}``. A season the player did
    not play returns an all-zero SituationGoals (logged by the caller, not an error). Raises
    UnderstatError only on a structurally broken payload (no ``groups``).
    """
    if not isinstance(payload, Mapping) or "groups" not in payload:
        raise UnderstatError(
            f"getPlayerData[{understat_id}] payload missing 'groups' "
            f"(keys: {sorted(payload.keys()) if isinstance(payload, Mapping) else type(payload).__name__})."
        )
    groups = payload["groups"]
    situation = groups.get("situation", {}) if isinstance(groups, Mapping) else {}
    by_situation = situation.get(season, {}) if isinstance(situation, Mapping) else {}

    def _g(name: str, field: str) -> int:
        rec = by_situation.get(name, {}) if isinstance(by_situation, Mapping) else {}
        return _to_int(rec.get(field)) if isinstance(rec, Mapping) else 0

    return SituationGoals(
        understat_id=understat_id,
        season=season,
        pen_goals=_g("Penalty", "goals"),
        pkatt=_g("Penalty", "shots"),
        fk_goals=_g("DirectFreekick", "goals"),
        fk_shots=_g("DirectFreekick", "shots"),
        setpiece_goals=_g("SetPiece", "goals") + _g("FromCorner", "goals"),
        setpiece_shots=_g("SetPiece", "shots") + _g("FromCorner", "shots"),
    )


# --------------------------------------------------------------------------- IO (impure)


def _client_get(method: str, url: str, *, data: dict[str, str] | None) -> bytes:
    """One Understat HTTP call (POST if data else GET). Raises UnderstatError on transport/non-2xx."""
    import httpx

    transport = httpx.HTTPTransport(retries=3)
    try:
        with httpx.Client(timeout=30.0, transport=transport, headers=_HEADERS) as client:
            resp = client.request(method, url, data=data)
            resp.raise_for_status()
            return resp.content
    except httpx.HTTPError as exc:  # transport error or non-2xx
        raise UnderstatError(f"Understat {method} {url} failed: {exc!r}") from exc


def _decode_json(raw: bytes, *, ctx: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UnderstatError(f"Understat {ctx}: response was not valid JSON ({exc}).") from exc


def fetch_player_season_stats(
    league: str,
    season: str,
    *,
    as_of: date | None = None,
    cache: ParquetCache | None = None,
) -> pd.DataFrame:
    """League master list (cache-first). ``league`` is a key of UNDERSTAT_LEAGUES; ``season`` start-year.

    Returns the parsed per-player frame and caches both the raw JSON and the parquet view.
    """
    as_of = as_of or datetime.now(UTC).date()
    cache = cache or ParquetCache()
    if league not in UNDERSTAT_LEAGUES:
        raise UnderstatError(
            f"League {league!r} not on Understat. Available: {sorted(UNDERSTAT_LEAGUES)}."
        )
    code = UNDERSTAT_LEAGUES[league]
    key = cache_key("understat_players", {"league": code, "season": season}, as_of)
    entry = cache.get(key)
    if entry is not None:
        payload = _decode_json(entry.raw_bytes(), ctx=f"players[{code}/{season}] (cached)")
        return parse_player_stats(payload, league=league, season=season)

    if network_disabled():
        raise NetworkDisabledError(
            f"Understat players cache miss for {code}/{season} (key={key}) and NETWORK_DISABLED is set."
        )

    url = f"{BASE_URL}{PLAYERS_STATS_EP}"
    log.info("understat.fetch.players", league=league, code=code, season=season)
    raw = _client_get("POST", url, data={"league": code, "season": season})
    payload = _decode_json(raw, ctx=f"players[{code}/{season}]")
    df = parse_player_stats(payload, league=league, season=season)
    cache.put_raw(key, raw, {"endpoint": PLAYERS_STATS_EP, "league": code, "season": season}, ext="json")
    cache.put_frame(key, df)
    log.info("understat.players.parsed", league=league, season=season, rows=len(df))
    return df


def fetch_player_situation(
    understat_id: str,
    season: str,
    *,
    as_of: date | None = None,
    cache: ParquetCache | None = None,
) -> SituationGoals:
    """Per-player dead-ball/set-piece GOAL profile for ``season`` (cache-first, idempotent).

    One getPlayerData call per id; cached hard so a re-run never re-fetches. The cache key is keyed on
    the id only (the raw payload carries ALL seasons) so different season requests reuse one fetch.
    """
    as_of = as_of or datetime.now(UTC).date()
    cache = cache or ParquetCache()
    key = cache_key("understat_player", {"id": understat_id}, as_of)
    entry = cache.get(key)
    if entry is not None:
        payload = _decode_json(entry.raw_bytes(), ctx=f"player[{understat_id}] (cached)")
        return parse_player_situation(payload, understat_id, season=season)

    if network_disabled():
        raise NetworkDisabledError(
            f"Understat player cache miss for id={understat_id} (key={key}) and NETWORK_DISABLED is set."
        )

    url = f"{BASE_URL}{PLAYER_DATA_EP}{understat_id}"
    log.info("understat.fetch.player", understat_id=understat_id)
    raw = _client_get("GET", url, data=None)
    payload = _decode_json(raw, ctx=f"player[{understat_id}]")
    sit = parse_player_situation(payload, understat_id, season=season)
    cache.put_raw(key, raw, {"endpoint": PLAYER_DATA_EP, "id": understat_id}, ext="json")
    return sit


__all__ = [
    "BASE_URL",
    "UNDERSTAT_LEAGUES",
    "SITUATIONS",
    "SituationGoals",
    "parse_player_stats",
    "parse_player_situation",
    "fetch_player_season_stats",
    "fetch_player_situation",
]
