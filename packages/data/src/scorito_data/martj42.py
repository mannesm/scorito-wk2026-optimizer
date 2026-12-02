"""martj42/international_results loader (CC0, no key).

Downloads results/goalscorers/shootouts/former_names from raw.githubusercontent.com, caches them,
and exposes:
  - load_fixture_draw()  -> FixtureDraw  (the 72 NA-scored WC2026 group matches, 12 groups A-L)
  - load_history()       -> HistoryFrames (results with NA rows FILTERED + goalscorers + shootouts)

Naming gotcha (research §3): team columns use CURRENT names (join key); the venue `country`
column uses HISTORICAL names — join teams on home_team/away_team, never on country.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from typing import Any

import pandas as pd
import yaml
from scorito_contracts import FixtureDraw, Match, Phase, TeamRef, resolve_team

from .cache import ParquetCache, cache_key
from .dependencies import get_logger, network_disabled, settings
from .errors import NetworkDisabledError, UpstreamSchemaError

log = get_logger(__name__)

RAW_BASE = "https://raw.githubusercontent.com/martj42/international_results/master"
WC_TOURNAMENT = "FIFA World Cup"

RESULTS_COLS = [
    "date", "home_team", "away_team", "home_score", "away_score",
    "tournament", "city", "country", "neutral",
]
GOALSCORERS_COLS = ["date", "home_team", "away_team", "team", "scorer", "minute", "own_goal", "penalty"]
SHOOTOUTS_COLS = ["date", "home_team", "away_team", "winner", "first_shooter"]
FORMER_NAMES_COLS = ["current", "former", "start_date", "end_date"]

_FILES = {
    "martj42_results": ("results.csv", RESULTS_COLS),
    "martj42_goalscorers": ("goalscorers.csv", GOALSCORERS_COLS),
    "martj42_shootouts": ("shootouts.csv", SHOOTOUTS_COLS),
    "martj42_former_names": ("former_names.csv", FORMER_NAMES_COLS),
}

_NA_TOKENS = {"NA", "", "nan", "NaN", "None"}

# default group-stage kickoff in UTC if config provides no per-match time (research: 19:00 UTC deadline,
# matches spread through the day; we anchor to 18:00 UTC for a stable, ordered default).
_DEFAULT_KICKOFF_UTC = time(18, 0, tzinfo=UTC)


@dataclass(frozen=True)
class HistoryFrames:
    """Typed historical rows for WP2 fallback / WP7 backtest. NA-scored results are filtered out."""

    results: pd.DataFrame  # finished matches only (home_score/away_score are ints)
    goalscorers: pd.DataFrame  # 8 cols incl. minute/own_goal/penalty
    shootouts: pd.DataFrame
    former_names: pd.DataFrame


# --------------------------------------------------------------------------- IO


async def _fetch_csv(source: str, *, as_of: date, cache: ParquetCache) -> pd.DataFrame:
    """Fetch a martj42 CSV (cache-first); returns the raw DataFrame (strings preserved)."""
    fname, expected_cols = _FILES[source]
    key = cache_key(source, {"file": fname}, as_of)
    entry = cache.get(key)
    if entry is not None:
        df = pd.read_csv(io.BytesIO(entry.raw_bytes()), dtype=str, keep_default_na=False)
        return _validate_cols(source, df, expected_cols)

    if network_disabled():
        raise NetworkDisabledError(
            f"martj42 cache miss for {fname} (key={key}) and NETWORK_DISABLED is set."
        )

    import httpx

    url = f"{RAW_BASE}/{fname}"
    log.info("martj42.fetch", url=url, source=source)
    transport = httpx.AsyncHTTPTransport(retries=3)
    async with httpx.AsyncClient(timeout=60.0, transport=transport) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        raw = resp.content
    cache.put_raw(key, raw, {"url": url, "as_of": as_of.isoformat()}, ext="csv")
    df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    df = _validate_cols(source, df, expected_cols)
    cache.put_frame(key, df)
    return df


def _validate_cols(source: str, df: pd.DataFrame, expected: list[str]) -> pd.DataFrame:
    if list(df.columns) != expected:
        raise UpstreamSchemaError(
            f"{source}: expected columns {expected}, got {list(df.columns)} (upstream layout changed)."
        )
    return df


# ------------------------------------------------------------------- history


def _is_na(v: Any) -> bool:
    return str(v).strip() in _NA_TOKENS


async def load_history(*, as_of: date | None = None, cache: ParquetCache | None = None) -> HistoryFrames:
    """Results (NA-scored rows FILTERED) + goalscorers + shootouts + former_names."""
    as_of = as_of or datetime.now(UTC).date()
    cache = cache or ParquetCache()

    results = await _fetch_csv("martj42_results", as_of=as_of, cache=cache)
    goalscorers = await _fetch_csv("martj42_goalscorers", as_of=as_of, cache=cache)
    shootouts = await _fetch_csv("martj42_shootouts", as_of=as_of, cache=cache)
    former = await _fetch_csv("martj42_former_names", as_of=as_of, cache=cache)

    # FILTER future fixtures (score == NA) for history; KEEP only finished matches.
    keep = ~results["home_score"].map(_is_na) & ~results["away_score"].map(_is_na)
    finished = pd.DataFrame(results[keep]).copy()
    finished["home_score"] = finished["home_score"].astype(int)
    finished["away_score"] = finished["away_score"].astype(int)

    # typed numeric columns for goalscorers (minute may be blank for some rows)
    gs = goalscorers.copy()
    gs["minute"] = pd.to_numeric(gs["minute"], errors="coerce")
    gs["own_goal"] = gs["own_goal"].str.lower().isin({"true", "1", "yes"})
    gs["penalty"] = gs["penalty"].str.lower().isin({"true", "1", "yes"})

    log.info(
        "martj42.history",
        results_total=len(results),
        results_finished=len(finished),
        goalscorers=len(gs),
        shootouts=len(shootouts),
    )
    return HistoryFrames(results=finished, goalscorers=gs, shootouts=shootouts, former_names=former)


# ---------------------------------------------------------------- fixtures


def _load_tournament_config() -> dict[str, Any]:
    path = settings().config_dir / "tournament_2026.yaml"
    if not path.exists():
        raise UpstreamSchemaError(f"Missing tournament config: {path}")
    return yaml.safe_load(path.read_text())


def _group_lookup(cfg: Mapping[str, Any]) -> dict[frozenset[str], str]:
    """Map each unordered team pair -> group letter, from the config group memberships."""
    pair_to_group: dict[frozenset[str], str] = {}
    for letter, members in cfg["groups"].items():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pair_to_group[frozenset({members[i], members[j]})] = letter
    return pair_to_group


def _parse_neutral(v: str) -> bool:
    s = str(v).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    raise UpstreamSchemaError(f"martj42 neutral flag not boolean: {v!r}")


def _build_fixture_rows(results: pd.DataFrame) -> list[dict[str, str]]:
    """The WC2026 draw = FIFA World Cup rows with NA scores (future fixtures), as str records."""
    wc = pd.DataFrame(results[results["tournament"] == WC_TOURNAMENT])
    is_na = wc["home_score"].map(_is_na) & wc["away_score"].map(_is_na)
    draw = pd.DataFrame(wc[is_na]).sort_values("date")
    return [{k: str(v) for k, v in rec.items()} for rec in draw.to_dict("records")]


def build_fixture_draw(results: pd.DataFrame, cfg: Mapping[str, Any]) -> FixtureDraw:
    """Pure: results DataFrame (raw strings) + tournament config -> FixtureDraw (72 group matches)."""
    draw = _build_fixture_rows(results)
    if len(draw) != cfg["format"]["group_matches"]:
        raise UpstreamSchemaError(
            f"Expected {cfg['format']['group_matches']} WC2026 group fixtures, found {len(draw)}."
        )

    pair_to_group = _group_lookup(cfg)
    hosts: dict[str, str] = cfg.get("hosts", {})

    matches: list[Match] = []
    groups_acc: dict[str, dict[str, TeamRef]] = {}
    counters: dict[str, int] = {}

    for row in draw:
        home_name = row["home_team"].strip()
        away_name = row["away_team"].strip()
        home = resolve_team(home_name)
        away = resolve_team(away_name)
        pair = frozenset({home_name, away_name})
        group = pair_to_group.get(pair)
        if group is None:
            raise UpstreamSchemaError(
                f"Fixture {home_name} vs {away_name} not found in any config group "
                "(config/tournament_2026.yaml is out of sync with martj42)."
            )

        neutral = _parse_neutral(row["neutral"])

        # Host cross-check (no silent fix). A host's HOME game must be non-neutral; everything
        # else neutral. We only validate the host-home invariant + the global "others neutral" rule.
        host_in_group = any(h_name in pair and hosts.get(h_name) == group for h_name in hosts)
        home_is_host = hosts.get(home_name) == group
        if home_is_host and neutral:
            raise UpstreamSchemaError(
                f"Host home game {home_name} vs {away_name} flagged neutral=True (expected False)."
            )
        if not host_in_group and not neutral:
            raise UpstreamSchemaError(
                f"Non-host game {home_name} vs {away_name} flagged neutral=False (expected True)."
            )

        counters[group] = counters.get(group, 0) + 1
        match_id = f"G_{group}_{counters[group]:02d}"
        kickoff = datetime.combine(
            date.fromisoformat(row["date"].strip()), _DEFAULT_KICKOFF_UTC
        )
        matches.append(
            Match(
                match_id=match_id,
                phase=Phase.GROUP,
                group=group,
                home=home,
                away=away,
                kickoff_utc=kickoff,
                neutral=neutral,
                venue=(row["city"].strip() or None),
            )
        )
        gacc = groups_acc.setdefault(group, {})
        gacc[home.iso3] = home
        gacc[away.iso3] = away

    groups_out: dict[str, tuple[TeamRef, ...]] = {}
    for letter in sorted(groups_acc):
        teams = tuple(groups_acc[letter].values())
        if len(teams) != 4:
            raise UpstreamSchemaError(f"Group {letter} has {len(teams)} teams, expected 4.")
        groups_out[letter] = teams
    if len(groups_out) != cfg["format"]["groups"]:
        raise UpstreamSchemaError(
            f"Built {len(groups_out)} groups, expected {cfg['format']['groups']}."
        )

    return FixtureDraw(matches=tuple(matches), groups=groups_out)


async def load_fixture_draw(*, as_of: date | None = None, cache: ParquetCache | None = None) -> FixtureDraw:
    """Download results.csv (cache-first) and build the 72-match WC2026 group FixtureDraw."""
    as_of = as_of or datetime.now(UTC).date()
    cache = cache or ParquetCache()
    results = await _fetch_csv("martj42_results", as_of=as_of, cache=cache)
    cfg = _load_tournament_config()
    return build_fixture_draw(results, cfg)
