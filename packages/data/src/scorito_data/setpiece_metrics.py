"""Consolidate Understat measured metrics + crosswalk them onto the WC squad (players.csv).

This is the DATA foundation for the data-driven penalty / set-piece "threat" model (it REPLACES the
LLM-from-memory taker guess). It does two things:

  1. ASSEMBLE a per-Understat-player metric table from the Big-5 league master lists (penalty goals,
     xG, npxG, shots, minutes, position, club) — PLUS, for matched squad players only, the per-season
     situation split (set-piece goals, direct-free-kick goals, penalty attempts) from getPlayerData.

  2. CROSSWALK the 1245 squad players (players.csv: display + team_iso3 + position) to those Understat
     records by NORMALISED NAME, disambiguating by club uniqueness and position class, and attach a
     match CONFIDENCE. Unmatched squad players keep NULL metrics (logged) — never a fabricated value.

R8 discipline: a wrong join attaches another player's penalty count to a topscorer pick and flips EV
up to 4x, so the matcher is CONSERVATIVE — ambiguous multi-candidate names below the confidence floor
are left UNMATCHED rather than guessed. We do NOT touch players.csv flags here (separate phase).

The matching + assembly functions are PURE (offline-tested with fixtures). Only ``build_crosswalk``
(the orchestrator) touches the network, and only through the cached understat fetchers.
"""

from __future__ import annotations

import csv
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
from unidecode import unidecode

from .cache import ParquetCache
from .dependencies import get_logger, settings
from .errors import SetpieceMetricsMissingError
from .understat import (
    UNDERSTAT_LEAGUES,
    SituationGoals,
    fetch_player_season_stats,
    fetch_player_situation,
)

log = get_logger(__name__)

# Understat season start-years to try, in order. 2025-2026 first; fall back to 2024-2025 when the
# current campaign is too sparse for a player (decided per the *aggregate* league row count below).
SEASONS = ("2025", "2024")

# fuzzy name acceptance floor — below this a (name) candidate is dropped, not guessed (R8).
FUZZY_THRESHOLD = 0.86

# R8 CONSUMER CONTRACT: fuzzy matches (method='fuzzy') are spelling-variant guesses and CANNOT be
# distinguished from genuine false positives by string similarity alone (e.g. 'Andy Robertson'->
# 'Andrew Robertson' [correct] scores identically to 'James Rodriguez'->'Jesus Rodriguez' [wrong]).
# They are therefore emitted at LOW confidence (< CONF_SUBSET). Downstream code that feeds metrics into
# the topscorer EV MUST gate on match_confidence >= TRUSTED_CONFIDENCE — that keeps exact_unique (1.0),
# exact_pos (0.9) and token_subset (0.85) and DROPS every fuzzy join.
TRUSTED_CONFIDENCE = 0.85
# minimum league rows for a season to be considered "populated enough" to be the primary season.
MIN_SEASON_ROWS = 50

# noise tokens stripped from a name before matching (suffixes / honorifics that vary across sources)
_NAME_NOISE = {"jr", "jnr", "junior", "snr", "sr"}

# confidence assigned to each match tier.
CONF_EXACT_UNIQUE = 1.0  # exactly one normalised-name hit
CONF_EXACT_POS = 0.9  # several name hits, disambiguated to one by position class
CONF_SUBSET = 0.85  # token-containment hit (e.g. 'Mbappe' subset of 'Mbappe Lottin') — surname shared
CONF_EXACT_AMBIGUOUS = 0.5  # several name hits, none uniquely resolvable -> kept but low confidence
CONF_FUZZY = 0.75  # no exact hit; a single fuzzy hit above FUZZY_THRESHOLD


# --------------------------------------------------------------------------- name normalisation (PURE)


def normalize_name(name: str) -> str:
    """Accent-fold, lowercase, strip punctuation/noise tokens, collapse whitespace.

    'Mbappé' -> 'mbappe'; 'Vítor Roque' -> 'vitor roque'; 'Vinícius Júnior' -> 'vinicius'
    (the trailing 'junior' noise token is dropped so 'Vinicius Jr'/'Vinícius Júnior' collapse).
    Uses unidecode for transliteration (Ø->O etc.) after NFKD normalisation.
    """
    # NFKD then unidecode handles both combining accents and special letters (ø, ß, ł...).
    folded = unidecode(unicodedata.normalize("NFKD", name))
    cleaned = []
    for ch in folded.lower():
        cleaned.append(ch if (ch.isalnum() or ch.isspace()) else " ")
    tokens = [t for t in "".join(cleaned).split() if t and t not in _NAME_NOISE]
    return " ".join(tokens)


def _last_token(norm: str) -> str:
    parts = norm.split()
    return parts[-1] if parts else ""


# --------------------------------------------------------------------------- crosswalk types


@dataclass(frozen=True)
class SquadPlayer:
    """The crosswalk input row from players.csv."""

    player_id: str
    display: str
    team_iso3: str
    position: str  # GK/DEF/MID/ATT


@dataclass(frozen=True)
class UnderstatPlayer:
    """A candidate Understat record (subset used by the matcher)."""

    understat_id: str
    player_name: str
    team_title: str
    position: str  # GK/DEF/MID/ATT or ''
    league: str
    season: str


@dataclass(frozen=True)
class CrosswalkMatch:
    """Outcome of matching one squad player to (at most) one Understat record."""

    player_id: str
    understat_id: str | None
    source_name: str | None
    source_club: str | None
    match_confidence: float
    method: str  # exact_unique | exact_pos | exact_ambiguous | fuzzy | none


# --------------------------------------------------------------------------- matcher (PURE)


def _index_understat(records: Sequence[UnderstatPlayer]) -> dict[str, list[UnderstatPlayer]]:
    """Group Understat records by normalised name. A player appearing in several seasons/leagues
    yields several records; we keep them all and pick within a name group during matching."""
    index: dict[str, list[UnderstatPlayer]] = {}
    for r in records:
        index.setdefault(normalize_name(r.player_name), []).append(r)
    return index


def _pick_best_season(cands: Sequence[UnderstatPlayer]) -> UnderstatPlayer:
    """Among duplicate records for the SAME understat player, prefer the most recent season we have.

    SEASONS is ordered newest-first, so the smallest index wins; ties (shouldn't happen) keep the
    first seen for determinism.
    """
    order = {s: i for i, s in enumerate(SEASONS)}
    return min(cands, key=lambda r: order.get(r.season, len(SEASONS)))


def _dedupe_by_id(cands: Sequence[UnderstatPlayer]) -> list[UnderstatPlayer]:
    """Collapse multiple season/league rows of the same understat_id to one (best season)."""
    by_id: dict[str, list[UnderstatPlayer]] = {}
    for c in cands:
        by_id.setdefault(c.understat_id, []).append(c)
    return [_pick_best_season(group) for group in by_id.values()]


def match_squad_player(
    squad: SquadPlayer,
    index: dict[str, list[UnderstatPlayer]],
) -> CrosswalkMatch:
    """PURE: resolve one squad player to an Understat record (or none).

    Strategy (conservative, R8):
      1. Exact normalised-name hit -> collapse duplicate seasons by id.
         - exactly one distinct understat player  -> exact_unique (conf 1.0)
         - several distinct players, exactly one shares the squad position class -> exact_pos (0.9)
         - several, none uniquely position-resolvable -> exact_ambiguous (0.5, lowest acceptable)
      2. No exact hit -> fuzzy over the name keys; a SINGLE key above FUZZY_THRESHOLD whose best
         record matches (or has unknown) the position class -> fuzzy (0.75). Anything ambiguous -> none.

    Position class is a weak signal (Understat infers it); a GK squad player NEVER matches an
    outfield-only record and vice versa, but unknown ('') Understat positions don't block a match.
    """
    norm = normalize_name(squad.display)
    if not norm:
        return CrosswalkMatch(squad.player_id, None, None, None, 0.0, "none")

    exact = index.get(norm)
    if exact:
        return _resolve_candidates(squad, _dedupe_by_id(exact), method_exact=True)

    sq_last = _last_token(norm)

    # token-containment tier (between exact and fuzzy): handles a source carrying an EXTRA surname
    # token vs the squad (or vice versa), e.g. squad 'Kylian Mbappe' <-> Understat 'Kylian Mbappe
    # Lottin', or 'Vinicius' <-> 'Vinicius Junior'. We require (a) one token set to be a subset of the
    # other, (b) the squad surname to be present in the key, and (c) exactly ONE distinct understat
    # player across all qualifying keys (else it's ambiguous -> defer to fuzzy/none).
    sq_tokens = set(norm.split())
    if len(sq_tokens) >= 2:
        subset_cands: list[UnderstatPlayer] = []
        for key, recs in index.items():
            key_tokens = set(key.split())
            if sq_last not in key_tokens:
                continue
            if not (sq_tokens <= key_tokens or key_tokens <= sq_tokens):
                continue
            subset_cands.extend(recs)
        deduped = _dedupe_by_id(subset_cands)
        if len({c.understat_id for c in deduped}) == 1:
            resolved = _resolve_candidates(squad, deduped, method_exact=False)
            if resolved.understat_id is not None:
                return CrosswalkMatch(
                    squad.player_id,
                    resolved.understat_id,
                    resolved.source_name,
                    resolved.source_club,
                    CONF_SUBSET,
                    "token_subset",
                )

    # fuzzy: best single key above threshold. Gate on LAST-NAME similarity (admits surname typos like
    # 'martineli'<->'martinelli') OR the squad surname appearing as a whole token in the key — this
    # avoids pathological full-string fuzz across unrelated names while tolerating spelling variants.
    best_key: str | None = None
    best_score = 0.0
    for key in index:
        key_last = _last_token(key)
        last_sim = SequenceMatcher(None, sq_last, key_last).ratio() if sq_last and key_last else 0.0
        if last_sim < 0.8 and sq_last not in key.split():
            continue
        score = SequenceMatcher(None, norm, key).ratio()
        if score > best_score:
            best_score, best_key = score, key
    if best_key is not None and best_score >= FUZZY_THRESHOLD:
        cands = _dedupe_by_id(index[best_key])
        resolved = _resolve_candidates(squad, cands, method_exact=False)
        if resolved.understat_id is not None:
            # scale the fuzzy match confidence by the string similarity, capped at CONF_FUZZY
            conf = min(CONF_FUZZY, resolved.match_confidence) * best_score
            return CrosswalkMatch(
                squad.player_id,
                resolved.understat_id,
                resolved.source_name,
                resolved.source_club,
                round(conf, 3),
                "fuzzy",
            )

    log.info("crosswalk.unmatched", player_id=squad.player_id, norm=norm, best_score=round(best_score, 3))
    return CrosswalkMatch(squad.player_id, None, None, None, 0.0, "none")


def _resolve_candidates(
    squad: SquadPlayer,
    cands: list[UnderstatPlayer],
    *,
    method_exact: bool,
) -> CrosswalkMatch:
    """Pick one Understat player from same-name candidates, by position class. PURE helper."""
    if not cands:
        return CrosswalkMatch(squad.player_id, None, None, None, 0.0, "none")

    # GK is never confused with outfield: drop class-incompatible candidates.
    def compatible(c: UnderstatPlayer) -> bool:
        if not c.position:  # unknown Understat position never blocks
            return True
        if squad.position == "GK":
            return c.position == "GK"
        if c.position == "GK":
            return False
        return True

    pool = [c for c in cands if compatible(c)]
    if not pool:
        # every candidate is class-incompatible (e.g. squad GK vs an outfield-only name twin). A
        # GK<->outfield join is exactly the R8 mistake — refuse it rather than fall back.
        log.info(
            "crosswalk.class_incompatible",
            player_id=squad.player_id,
            squad_pos=squad.position,
            cand_pos=[c.position for c in cands],
        )
        return CrosswalkMatch(squad.player_id, None, None, None, 0.0, "none")

    if len(pool) == 1:
        c = pool[0]
        conf = CONF_EXACT_UNIQUE if method_exact else CONF_FUZZY
        method = "exact_unique" if method_exact else "fuzzy"
        return CrosswalkMatch(squad.player_id, c.understat_id, c.player_name, c.team_title, conf, method)

    # several candidates: disambiguate by EXACT position class match
    pos_hits = [c for c in pool if c.position == squad.position]
    if len(pos_hits) == 1:
        c = pos_hits[0]
        return CrosswalkMatch(
            squad.player_id, c.understat_id, c.player_name, c.team_title, CONF_EXACT_POS, "exact_pos"
        )

    # still ambiguous: keep the highest-scoring (most goals) but flag low confidence
    log.warning(
        "crosswalk.ambiguous",
        player_id=squad.player_id,
        n_candidates=len(pool),
        clubs=[c.team_title for c in pool],
    )
    c = pool[0]
    return CrosswalkMatch(
        squad.player_id,
        c.understat_id,
        c.player_name,
        c.team_title,
        CONF_EXACT_AMBIGUOUS,
        "exact_ambiguous",
    )


# --------------------------------------------------------------------------- table assembly (PURE)


# the final joined columns written to parquet / csv
JOINED_COLS = [
    "player_id",
    "display",
    "team_iso3",
    "position",
    "understat_id",
    "source_name",
    "source_club",
    "match_confidence",
    "match_method",
    "pk",  # penalty goals (alias kept for the brief's vocabulary)
    "pkatt",  # penalty attempts (Penalty.shots)
    "gls",  # total goals
    "min",  # minutes
    "ck",  # NULL: corner-taking not available (FBref blocked)
    "fk",  # NULL: free-kick-taking not available (FBref blocked)
    "pen_goals",
    "setpiece_goals",
    "fk_goals",
    "npxg",
    "xg",
    "shots",
    "metric_season",
]


def assemble_joined_table(
    squad: Sequence[SquadPlayer],
    matches: Sequence[CrosswalkMatch],
    stats_by_id: dict[str, dict[str, object]],
    situation_by_id: dict[str, SituationGoals],
) -> pd.DataFrame:
    """PURE: combine squad rows + matches + per-id league stats + per-id situation split.

    ``stats_by_id`` maps understat_id -> the parsed getPlayersStats row (dict). ``situation_by_id``
    maps understat_id -> SituationGoals. Unmatched players (no understat_id) get all-null metrics.
    ``ck``/``fk`` (taker counts) are always null in this phase — FBref is blocked.
    """
    by_id = {m.player_id: m for m in matches}
    rows: list[dict[str, object]] = []
    for s in squad:
        m = by_id.get(s.player_id)
        row: dict[str, object] = {
            "player_id": s.player_id,
            "display": s.display,
            "team_iso3": s.team_iso3,
            "position": s.position,
            "understat_id": None,
            "source_name": None,
            "source_club": None,
            "match_confidence": 0.0,
            "match_method": "none",
            "pk": None,
            "pkatt": None,
            "gls": None,
            "min": None,
            "ck": None,
            "fk": None,
            "pen_goals": None,
            "setpiece_goals": None,
            "fk_goals": None,
            "npxg": None,
            "xg": None,
            "shots": None,
            "metric_season": None,
        }
        if m is not None and m.understat_id is not None:
            row["understat_id"] = m.understat_id
            row["source_name"] = m.source_name
            row["source_club"] = m.source_club
            row["match_confidence"] = m.match_confidence
            row["match_method"] = m.method
            stat = stats_by_id.get(m.understat_id)
            if stat is not None:
                row["pk"] = stat.get("pen_goals")
                row["pen_goals"] = stat.get("pen_goals")
                row["gls"] = stat.get("goals")
                row["min"] = stat.get("minutes")
                row["npxg"] = stat.get("npxg")
                row["xg"] = stat.get("xg")
                row["shots"] = stat.get("shots")
                row["metric_season"] = stat.get("season")
            sit = situation_by_id.get(m.understat_id)
            if sit is not None:
                row["pkatt"] = sit.pkatt
                row["setpiece_goals"] = sit.setpiece_goals
                row["fk_goals"] = sit.fk_goals
                # prefer the situation Penalty.goals as the authoritative pen_goals if present
                if sit.pkatt or sit.pen_goals:
                    row["pen_goals"] = sit.pen_goals
                    row["pk"] = sit.pen_goals
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=JOINED_COLS)


# --------------------------------------------------------------------------- coverage report (PURE)


# strong teams whose topscorers we actually pick (per the brief / R8 watch-list).
# iso3 per team_crosswalk.csv: Portugal=PRT, Netherlands=NLD (NOT the football-style POR/NED).
STRONG_TEAMS = ("ESP", "FRA", "ENG", "PRT", "BRA", "ARG", "GER", "NLD")


def coverage_report(joined: pd.DataFrame) -> dict[str, object]:
    """PURE: overall + per-strong-team crosswalk match rate from the joined table."""
    total = len(joined)
    matched_mask = joined["understat_id"].notna()
    overall = float(matched_mask.mean()) if total else 0.0
    per_team: dict[str, dict[str, object]] = {}
    for iso3, grp in joined.groupby("team_iso3"):
        n = len(grp)
        m = int(grp["understat_id"].notna().sum())
        per_team[str(iso3)] = {"n": n, "matched": m, "rate": round(m / n, 3) if n else 0.0}
    strong = {t: per_team.get(t, {"n": 0, "matched": 0, "rate": 0.0}) for t in STRONG_TEAMS}
    return {
        "total_players": total,
        "matched": int(matched_mask.sum()),
        "overall_rate": round(overall, 3),
        "per_team": per_team,
        "strong_teams": strong,
    }


# --------------------------------------------------------------------------- orchestrator (impure)


def _load_squad() -> list[SquadPlayer]:
    """Load players.csv into SquadPlayer rows (via contracts.load_players)."""
    from scorito_contracts import load_players

    return [
        SquadPlayer(
            player_id=p.player_id,
            display=p.display,
            team_iso3=p.team.iso3,
            position=p.position.value,
        )
        for p in load_players()
    ]


def _pick_primary_season(cache: ParquetCache, as_of: date | None) -> tuple[str, dict[str, int]]:
    """Fetch each league's master list for SEASONS[0]; if too sparse, fall back to SEASONS[1].

    Returns (chosen_season, {league: row_count}). Sparsity is judged on the aggregate big-5 count.
    """
    counts: dict[str, int] = {}
    primary = SEASONS[0]
    for league in UNDERSTAT_LEAGUES:
        df = fetch_player_season_stats(league, primary, as_of=as_of, cache=cache)
        counts[league] = len(df)
    if sum(counts.values()) >= MIN_SEASON_ROWS * len(UNDERSTAT_LEAGUES):
        return primary, counts
    log.warning("crosswalk.season_fallback", primary=primary, counts=counts, fallback=SEASONS[1])
    fb = SEASONS[1]
    counts = {}
    for league in UNDERSTAT_LEAGUES:
        counts[league] = len(fetch_player_season_stats(league, fb, as_of=as_of, cache=cache))
    return fb, counts


def build_crosswalk(
    *,
    as_of: date | None = None,
    cache: ParquetCache | None = None,
    fetch_situations: bool = True,
    write_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run the full ingest + crosswalk + assembly, returning (joined_table, coverage_report).

    Network only through the cached understat fetchers (idempotent — re-runs are free). Per-player
    situation detail is fetched ONLY for matched squad players (bounded cost, R8). When
    ``write_outputs`` is set, writes a cached parquet + ``data/static/player_setpiece_metrics.csv``.
    """
    cache = cache or ParquetCache()
    squad = _load_squad()

    season, counts = _pick_primary_season(cache, as_of)
    log.info("crosswalk.season", season=season, league_counts=counts)

    # build the Understat candidate index across all leagues for the chosen season
    records: list[UnderstatPlayer] = []
    stats_by_id: dict[str, dict[str, object]] = {}
    for league in UNDERSTAT_LEAGUES:
        df = fetch_player_season_stats(league, season, as_of=as_of, cache=cache)
        for rec in df.to_dict("records"):
            uid = str(rec["understat_id"])
            records.append(
                UnderstatPlayer(
                    understat_id=uid,
                    player_name=str(rec["player_name"]),
                    team_title=str(rec["team_title"]),
                    position=str(rec["position"]),
                    league=league,
                    season=season,
                )
            )
            # keep the highest-goal row if an id appears twice (shouldn't within one season)
            if uid not in stats_by_id or int(rec["goals"]) > int(stats_by_id[uid]["goals"]):  # type: ignore[call-overload]
                stats_by_id[uid] = rec

    index = _index_understat(records)
    matches = [match_squad_player(s, index) for s in squad]

    # situation detail only for matched ids (bounded)
    situation_by_id: dict[str, SituationGoals] = {}
    if fetch_situations:
        matched_ids = sorted({m.understat_id for m in matches if m.understat_id is not None})
        log.info("crosswalk.situations.fetch", n=len(matched_ids))
        for uid in matched_ids:
            situation_by_id[uid] = fetch_player_situation(uid, season, as_of=as_of, cache=cache)

    joined = assemble_joined_table(squad, matches, stats_by_id, situation_by_id)
    report = coverage_report(joined)
    log.info(
        "crosswalk.done",
        season=season,
        overall_rate=report["overall_rate"],
        matched=report["matched"],
        total=report["total_players"],
    )

    if write_outputs:
        _write_outputs(joined, season, cache)
    return joined, report


def _write_outputs(joined: pd.DataFrame, season: str, cache: ParquetCache) -> None:
    """Write the joined metrics to a cached parquet + data/static/player_setpiece_metrics.csv."""
    from .cache import cache_key

    key = cache_key("understat_metrics", {"season": season, "kind": "joined"}, date.today())
    payload = joined.to_json(orient="records") or "[]"
    cache.put_raw(
        key,
        payload.encode("utf-8"),
        {"season": season, "rows": len(joined), "kind": "joined_metrics"},
        ext="json",
    )
    cache.put_frame(key, joined)
    out_csv = settings().static_dir / "player_setpiece_metrics.csv"
    joined.to_csv(out_csv, index=False)
    log.info("crosswalk.written", parquet_key=key, csv=str(out_csv), rows=len(joined))


def load_setpiece_metrics(path: Path | None = None) -> dict[str, dict[str, str]]:
    """Return player_id -> metric row; raise SetpieceMetricsMissingError if the CSV is absent."""
    path = path or settings().static_dir / "player_setpiece_metrics.csv"
    if not path.exists():
        raise SetpieceMetricsMissingError(
            f"{path} not found; build it with `uv run python scripts/fetch_setpiece_metrics.py`"
        )
    with path.open(newline="") as f:
        return {pid: row for row in csv.DictReader(f) if (pid := (row.get("player_id") or "").strip())}


def match_as_dict(m: CrosswalkMatch) -> dict[str, object]:
    """Serialise a CrosswalkMatch (audit). PURE."""
    return asdict(m)


__all__ = [
    "normalize_name",
    "SquadPlayer",
    "UnderstatPlayer",
    "CrosswalkMatch",
    "match_squad_player",
    "assemble_joined_table",
    "coverage_report",
    "build_crosswalk",
    "load_setpiece_metrics",
    "JOINED_COLS",
    "STRONG_TEAMS",
    "SEASONS",
    "FUZZY_THRESHOLD",
    "TRUSTED_CONFIDENCE",
    "match_as_dict",
]
