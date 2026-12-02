"""Wikipedia '2026 FIFA World Cup squads' loader -> player -> position/team rows.

Page structure (verified 2026-06): each national squad is a `table.wikitable` immediately
preceded by an `h3`/`h2` heading carrying the team name (== martj42_name join key). Columns:
  No. | Pos. | Player | Date of birth (age) | Caps | Goals | Club
The Pos. cell renders as "<sortdigit> <ABBR>" e.g. "1 GK", "2 DF", "3 MF", "4 FW".

Position mapping (R8 — a misclass flips topscorer EV up to 4x, so an unmappable string RAISES,
never defaults to MID):
  GK -> GK ; DF -> DEF ; MF -> MID ; FW -> ATT
position_source is always 'provisional' (third-party; gets a manual spot-check before WP4).
"""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, date, datetime

from scorito_contracts import Player, Position, TeamRef, load_teams

from .cache import ParquetCache, cache_key
from .dependencies import get_logger, network_disabled
from .errors import NetworkDisabledError, PositionMappingError, TeamResolutionError, UpstreamSchemaError

log = get_logger(__name__)

SQUADS_URL = "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_squads"

_POSITION_MAP = {
    "GK": Position.GK,
    "DF": Position.DEF,
    "MF": Position.MID,
    "FW": Position.ATT,
}
_EXPECTED_HEADER = ["No.", "Pos.", "Player", "Date of birth (age)", "Caps", "Goals", "Club"]
_POS_RE = re.compile(r"\b(GK|DF|MF|FW)\b")


def map_position(raw: str) -> Position:
    """Map a Wikipedia Pos. cell ('1 GK', 'DF', 'FW (captain)') to a Position. Raises if unmappable."""
    m = _POS_RE.search(raw.upper())
    if not m:
        raise PositionMappingError(
            f"Could not map position string {raw!r} to GK/DEF/MID/ATT (R8: no default-to-MID)."
        )
    return _POSITION_MAP[m.group(1)]


def _slugify(display: str) -> str:
    norm = unicodedata.normalize("NFKD", display).encode("ascii", "ignore").decode("ascii")
    norm = re.sub(r"[^a-zA-Z0-9]+", "_", norm).strip("_").lower()
    return norm or "player"


def _resolve_team_optional(name: str) -> TeamRef | None:
    """Resolve a heading team name to a TeamRef via the crosswalk; None if not one of the 48."""
    index = {}
    for t in load_teams():
        for key in (t.iso3, t.display, t.martj42_name, t.elo_name):
            if key:
                index[key.strip().lower()] = t
    return index.get(name.strip().lower())


def parse_squads_html(html: str) -> list[Player]:
    """Pure parse: squads HTML -> list[Player]. Skips non-squad tables; raises on bad positions."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    tables = soup.select("table.wikitable")
    if not tables:
        raise UpstreamSchemaError("No wikitable found in squads HTML (layout changed?).")

    players: list[Player] = []
    seen_ids: set[str] = set()
    teams_seen: set[str] = set()

    for tbl in tables:
        rows = tbl.find_all("tr")
        if not rows:
            continue
        header = [c.get_text(" ", strip=True) for c in rows[0].find_all(["th", "td"])]
        if header != _EXPECTED_HEADER:
            continue  # not a squad table (e.g. a summary / legend table)

        # nearest preceding heading = team name
        heading_el = tbl.find_previous(["h2", "h3", "h4"])
        team_name = None
        while heading_el is not None:
            span = heading_el.find("span", class_="mw-headline") or heading_el
            txt = span.get_text(strip=True)
            if txt:
                team_name = txt
                break
            heading_el = heading_el.find_previous(["h2", "h3", "h4"])
        if not team_name:
            raise UpstreamSchemaError("Squad table without a preceding team heading.")

        team = _resolve_team_optional(team_name)
        if team is None:
            # heading isn't one of the 48 WC2026 teams (e.g. a section header) -> skip
            log.info("squads.skip_unknown_team", heading=team_name)
            continue
        teams_seen.add(team.iso3)

        for r in rows[1:]:
            cells = r.find_all(["th", "td"])
            if len(cells) < 7:
                continue
            pos_raw = cells[1].get_text(" ", strip=True)
            player_name = cells[2].get_text(" ", strip=True)
            if not player_name:
                continue
            # strip trailing (captain) / footnote markers
            player_name = re.sub(r"\s*\([^)]*captain[^)]*\)", "", player_name, flags=re.I).strip()
            player_name = re.sub(r"\[\d+\]", "", player_name).strip()
            position = map_position(pos_raw)

            pid = f"{team.iso3}_{_slugify(player_name)}"
            n = 1
            base = pid
            while pid in seen_ids:
                n += 1
                pid = f"{base}_{n}"
            seen_ids.add(pid)

            players.append(
                Player(
                    player_id=pid,
                    display=player_name,
                    team=team,
                    position=position,
                    position_source="provisional",
                )
            )

    if not players:
        raise UpstreamSchemaError("Parsed zero players from squads HTML (selector / crosswalk mismatch).")
    log.info("squads.parsed", players=len(players), teams=len(teams_seen))
    return players


async def _fetch_html(*, as_of: date, cache: ParquetCache) -> str:
    key = cache_key("wikipedia_squads", {"url": SQUADS_URL}, as_of)
    entry = cache.get(key)
    if entry is not None:
        return entry.raw_bytes().decode("utf-8")

    if network_disabled():
        raise NetworkDisabledError(
            f"Squads cache miss (key={key}) and NETWORK_DISABLED is set."
        )

    import httpx

    log.info("squads.fetch", url=SQUADS_URL)
    transport = httpx.AsyncHTTPTransport(retries=3)
    async with httpx.AsyncClient(timeout=60.0, transport=transport, follow_redirects=True) as client:
        resp = await client.get(SQUADS_URL, headers={"User-Agent": "wc-scorito-ai/0.1 (research)"})
        resp.raise_for_status()
        raw = resp.content
    cache.put_raw(key, raw, {"url": SQUADS_URL, "as_of": as_of.isoformat()}, ext="html")
    return raw.decode("utf-8")


async def load_squads(*, as_of: date | None = None, cache: ParquetCache | None = None) -> list[Player]:
    """Download + parse the Wikipedia squads page into a list[Player] (position_source=provisional)."""
    as_of = as_of or datetime.now(UTC).date()
    cache = cache or ParquetCache()
    html = await _fetch_html(as_of=as_of, cache=cache)
    return parse_squads_html(html)


def players_to_csv_rows(players: list[Player]) -> list[dict[str, str]]:
    """Flatten Players to the players.csv row schema the WP0 crosswalk loader reads."""
    rows: list[dict[str, str]] = []
    for p in players:
        rows.append(
            {
                "player_id": p.player_id,
                "display": p.display,
                "team_iso3": p.team.iso3,
                "position": str(p.position),
                "position_source": p.position_source,
                "is_penalty_taker": "true" if p.is_penalty_taker else "false",
                "is_set_piece_taker": "true" if p.is_set_piece_taker else "false",
            }
        )
    return rows


__all__ = [
    "load_squads",
    "parse_squads_html",
    "map_position",
    "players_to_csv_rows",
    "SQUADS_URL",
    "TeamResolutionError",
]
