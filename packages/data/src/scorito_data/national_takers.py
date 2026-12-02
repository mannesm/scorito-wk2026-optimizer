"""Curated national-team penalty / set-piece takers — the authoritative "WHO".

This module turns ``config/national_takers.yaml`` (the human-curated, rotowire-sourced "who takes
penalties / free-kicks / corners for each NATIONAL team", VERIFIED-grade) into:

  1. a per-team resolution of every taker NAME to a roster ``player_id`` in ``data/static/players.csv``
     (the team is fixed first, so the candidate set is the ~26-player roster — small + verifiable), and
  2. ``data/static/penalty_takers.csv`` — the consumer table the topscorer E[goals] penalty fold-in
     reads (player_id, team_iso3, role, p_taker, conversion, source).

It REPLACES the Phase-2 LLM-reasoned "who" with a curated, verified source. Club metrics (Understat)
answer HOW GOOD (penalty conversion); THIS answers WHO. (ADR-0013.)

R8 discipline: a wrong taker flag x the 4:2:1 multiplier flips a topscorer EV up to 4x, so resolution
is CONSERVATIVE — exact (accent/case-folded) first, then a guarded SAME-TEAM-ONLY fuzzy (never across
teams). Every unresolved (team, role, name) is LOGGED and COLLECTED, never cross-team guessed. The
``team`` name itself is resolved via a local minimal alias resolver mirroring orchestration's
``odds_join._ALIASES`` (we do NOT import orchestration into data).

PURE except ``emit_penalty_takers_csv`` / ``load_national_takers`` (file I/O). The resolver functions
are offline-tested with fixtures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import yaml

from .dependencies import get_logger, settings
from .errors import DataError
from .setpiece_metrics import TRUSTED_CONFIDENCE, normalize_name

log = get_logger(__name__)

# --------------------------------------------------------------------------- constants / policy

# provenance stamp for curated-driven rows / flags. This is the VERIFIED grade that GATES the topscorer
# E[goals] penalty fold-in (the fold-in fires only on flag_source == this AND a penalty_takers.csv row).
FLAG_SOURCE = "national_curated"

# roles emitted to penalty_takers.csv.
ROLE_PENALTY_PRIMARY = "penalty_primary"
ROLE_PENALTY_BACKUP = "penalty_backup"
ROLE_SET_PIECE = "set_piece"
PENALTY_ROLES: frozenset[str] = frozenset({ROLE_PENALTY_PRIMARY, ROLE_PENALTY_BACKUP})

# default penalty conversion when the player has no TRUSTED metric row with enough attempts.
DEFAULT_CONVERSION = 0.75
# minimum penalty ATTEMPTS for a player's measured pk/pkatt to override the default conversion.
MIN_PKATT_FOR_CONVERSION = 3

# same-team fuzzy resolution bar (we only ever fuzzy WITHIN the fixed team roster — never across teams):
#   - last-token (surname) similarity must clear this (admits spelling variants like
#     'Tamari'<->'Al-Taamari'), and
#   - the best candidate must beat the 2nd-best by this margin (so a close two-way tie is DROPPED).
FUZZY_LASTTOK_THRESHOLD = 0.88
FUZZY_MARGIN = 0.12

# minimum measured set-piece (open-play set-piece) goals for the "genuine aerial threat" secondary flag.
MIN_SETPIECE_GOALS_SECONDARY = 2

# YAML team-name -> team_crosswalk display/elo name. Mirrors orchestration odds_join._ALIASES minimally;
# most YAML names already match the crosswalk ``display`` column exactly, so only the genuine spelling
# gaps are listed here.
_TEAM_ALIASES: dict[str, str] = {
    "bosnia-herzegovina": "Bosnia and Herzegovina",
    "turkiye": "Turkey",
}


# --------------------------------------------------------------------------- parsed structures


@dataclass(frozen=True)
class TakerEntry:
    """One YAML team row: the curated who-takes-what for a national team (names verbatim)."""

    team: str
    penalty_primary: str | None
    penalty_backup: str | None
    free_kick: str | None
    corner: str | None


@dataclass(frozen=True)
class NationalTakers:
    """The parsed ``national_takers.yaml`` — meta probabilities + per-team taker entries."""

    p_taker_primary: float
    p_taker_backup: float
    default_confidence: float
    source: str
    teams: tuple[TakerEntry, ...]


@dataclass(frozen=True)
class ResolvedTaker:
    """One taker NAME resolved to a roster player_id within its (already-resolved) team."""

    team: str
    team_iso3: str
    role: str  # penalty_primary | penalty_backup | set_piece
    name: str  # verbatim YAML name
    player_id: str
    player_display: str
    position: str
    method: str  # exact | fuzzy_same_team


@dataclass(frozen=True)
class UnresolvedTaker:
    """A (team, role, name) the resolver refused to assign — REPORTED + dropped, never guessed."""

    team: str
    team_iso3: str | None  # None when the TEAM itself did not resolve
    role: str
    name: str
    reason: str


@dataclass(frozen=True)
class ResolveResult:
    """Outcome of resolving the whole curated file against the rosters."""

    resolved: tuple[ResolvedTaker, ...]
    unresolved: tuple[UnresolvedTaker, ...]


# --------------------------------------------------------------------------- loading (I/O)


def load_national_takers(path: str | Path | None = None) -> NationalTakers:
    """Load + parse ``config/national_takers.yaml`` into a ``NationalTakers``.

    Raises ``DataError`` on a missing file or a structurally invalid document (no ``teams`` /
    ``meta``) — no silent failures. ``"?"``-style empty backups are simply absent (None).
    """
    p = Path(path) if path else settings().config_dir / "national_takers.yaml"
    if not p.exists():
        raise DataError(f"national_takers.yaml not found at {p}")
    raw = yaml.safe_load(p.read_text())
    if not isinstance(raw, Mapping):
        raise DataError(f"national_takers.yaml at {p} is not a mapping.")
    meta = raw.get("meta") or {}
    teams_raw = raw.get("teams")
    if not isinstance(teams_raw, list) or not teams_raw:
        raise DataError(f"national_takers.yaml at {p} has no 'teams' list.")

    def _name(row: Mapping[str, object], key: str) -> str | None:
        v = row.get(key)
        if v is None:
            return None
        text = str(v).strip()
        return text or None

    teams: list[TakerEntry] = []
    for row in teams_raw:
        if not isinstance(row, Mapping) or not row.get("team"):
            raise DataError(f"national_takers.yaml has a team row without a 'team': {row!r}")
        teams.append(
            TakerEntry(
                team=str(row["team"]).strip(),
                penalty_primary=_name(row, "penalty_primary"),
                penalty_backup=_name(row, "penalty_backup"),
                free_kick=_name(row, "free_kick"),
                corner=_name(row, "corner"),
            )
        )
    return NationalTakers(
        p_taker_primary=float(meta.get("p_taker_primary", 0.75)),
        p_taker_backup=float(meta.get("p_taker_backup", 0.20)),
        default_confidence=float(meta.get("default_confidence", 0.85)),
        source=str(meta.get("source", "national_curated")),
        teams=tuple(teams),
    )


# --------------------------------------------------------------------------- team-name resolution


def _team_index(team_rows: Sequence[Mapping[str, object]]) -> dict[str, str]:
    """name (lowercased) -> iso3 over every crosswalk column (iso3/display/martj42/elo)."""
    idx: dict[str, str] = {}
    for r in team_rows:
        iso = str(r.get("iso3") or "").strip()
        if not iso:
            continue
        for col in ("iso3", "display", "martj42_name", "elo_name"):
            key = str(r.get(col) or "").strip().lower()
            if key:
                idx.setdefault(key, iso)
    return idx


def resolve_team_iso3(team_name: str, team_index: Mapping[str, str]) -> str | None:
    """Resolve a YAML team name to an iso3 via exact crosswalk match, then a minimal alias map.

    Mirrors the alias spirit of ``odds_join._ALIASES`` but is local to scorito_data (no cross-package
    import). Returns ``None`` (caller reports) when the team cannot be resolved.
    """
    low = team_name.strip().lower()
    if low in team_index:
        return team_index[low]
    alias = _TEAM_ALIASES.get(low)
    if alias is not None and alias.strip().lower() in team_index:
        return team_index[alias.strip().lower()]
    return None


# --------------------------------------------------------------------------- name -> player_id


@dataclass(frozen=True)
class _RosterPlayer:
    player_id: str
    display: str
    position: str


def _roster_by_team(players_rows: Sequence[Mapping[str, object]]) -> dict[str, list[_RosterPlayer]]:
    by_team: dict[str, list[_RosterPlayer]] = {}
    for r in players_rows:
        iso = str(r.get("team_iso3") or "").strip()
        if not iso:
            continue
        by_team.setdefault(iso, []).append(
            _RosterPlayer(
                player_id=str(r.get("player_id") or "").strip(),
                display=str(r.get("display") or "").strip(),
                position=str(r.get("position") or "").strip(),
            )
        )
    return by_team


def _resolve_name_in_roster(
    name: str, roster: Sequence[_RosterPlayer]
) -> tuple[_RosterPlayer | None, str]:
    """Resolve a taker NAME to a roster player WITHIN one team. Returns (player|None, method).

    1. exact accent/case-folded match (the dominant path: 92/93 takers resolve here).
    2. SAME-TEAM-ONLY guarded fuzzy: the best surname (last-token) similarity must clear
       FUZZY_LASTTOK_THRESHOLD AND beat the runner-up by FUZZY_MARGIN. We NEVER fuzzy across teams.
    """
    target = normalize_name(name)
    if not target:
        return None, "empty_name"
    by_norm = {normalize_name(p.display): p for p in roster}
    hit = by_norm.get(target)
    if hit is not None:
        return hit, "exact"

    # guarded same-team fuzzy on surname (last-token) similarity, with a runner-up margin.
    tgt_last = target.split()[-1]
    scored: list[tuple[float, _RosterPlayer]] = []
    for p in roster:
        cand = normalize_name(p.display)
        if not cand:
            continue
        cand_last = cand.split()[-1]
        scored.append((SequenceMatcher(None, tgt_last, cand_last).ratio(), p))
    if not scored:
        return None, "no_roster"
    scored.sort(key=lambda t: t[0], reverse=True)
    best_score, best = scored[0]
    runner = scored[1][0] if len(scored) > 1 else 0.0
    if best_score >= FUZZY_LASTTOK_THRESHOLD and (best_score - runner) >= FUZZY_MARGIN:
        return best, "fuzzy_same_team"
    return None, "no_match"


# --------------------------------------------------------------------------- resolve the whole file


def resolve_takers(
    takers: NationalTakers,
    players_rows: Sequence[Mapping[str, object]],
    team_rows: Sequence[Mapping[str, object]],
) -> ResolveResult:
    """Resolve every taker name to a roster player_id. PURE.

    ``players_rows`` are players.csv dict rows; ``team_rows`` are team_crosswalk.csv dict rows. For
    each team: resolve the team name -> iso3 (alias+exact), then resolve every penalty/free_kick/corner
    name WITHIN that team's roster (exact, then guarded same-team fuzzy). Penalty primary/backup ->
    penalty_* roles; free_kick + corner -> set_piece role (the curated "who takes set pieces"). Every
    unresolved (team, role, name) is collected and logged — NEVER cross-team guessed (R8).
    """
    team_index = _team_index(team_rows)
    roster_by_team = _roster_by_team(players_rows)

    resolved: list[ResolvedTaker] = []
    unresolved: list[UnresolvedTaker] = []

    for entry in takers.teams:
        iso = resolve_team_iso3(entry.team, team_index)
        role_names: list[tuple[str, str | None]] = [
            (ROLE_PENALTY_PRIMARY, entry.penalty_primary),
            (ROLE_PENALTY_BACKUP, entry.penalty_backup),
            (ROLE_SET_PIECE, entry.free_kick),
            (ROLE_SET_PIECE, entry.corner),
        ]
        if iso is None:
            log.warning("national_takers.unresolved_team", team=entry.team)
            for role, nm in role_names:
                if nm:
                    unresolved.append(
                        UnresolvedTaker(entry.team, None, role, nm, "team_unresolved")
                    )
            continue

        roster = roster_by_team.get(iso, [])
        if not roster:
            log.warning("national_takers.empty_roster", team=entry.team, iso3=iso)
        # de-dupe set_piece names within a team (free_kick == corner taker is common) by player_id.
        seen_setpiece_pids: set[str] = set()
        for role, nm in role_names:
            if not nm:
                continue
            player, method = _resolve_name_in_roster(nm, roster)
            if player is None:
                log.warning(
                    "national_takers.unresolved_name",
                    team=entry.team,
                    iso3=iso,
                    role=role,
                    name=nm,
                    reason=method,
                )
                unresolved.append(UnresolvedTaker(entry.team, iso, role, nm, method))
                continue
            if role == ROLE_SET_PIECE:
                if player.player_id in seen_setpiece_pids:
                    continue
                seen_setpiece_pids.add(player.player_id)
            if method == "fuzzy_same_team":
                log.info(
                    "national_takers.fuzzy_resolved",
                    team=entry.team,
                    iso3=iso,
                    role=role,
                    name=nm,
                    matched=player.display,
                    player_id=player.player_id,
                )
            resolved.append(
                ResolvedTaker(
                    team=entry.team,
                    team_iso3=iso,
                    role=role,
                    name=nm,
                    player_id=player.player_id,
                    player_display=player.display,
                    position=player.position,
                    method=method,
                )
            )

    log.info(
        "national_takers.resolved",
        teams=len(takers.teams),
        resolved=len(resolved),
        unresolved=len(unresolved),
    )
    return ResolveResult(resolved=tuple(resolved), unresolved=tuple(unresolved))


# --------------------------------------------------------------------------- conversion from metrics


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, float):
        return None if value != value else value  # NaN
    if isinstance(value, int):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _is_trusted(row: Mapping[str, object]) -> bool:
    conf = _to_float(row.get("match_confidence"))
    uid = row.get("understat_id")
    has_uid = uid is not None and str(uid).strip() != "" and _to_float(uid) is not None
    return has_uid and conf is not None and conf >= TRUSTED_CONFIDENCE


def conversion_for(player_id: str, metrics: Mapping[str, Mapping[str, object]]) -> float:
    """Penalty conversion = pk/pkatt from a player's TRUSTED metric row when pkatt >= 3, else default.

    A small attempt count makes the empirical rate noisy, so below MIN_PKATT_FOR_CONVERSION we use the
    DEFAULT_CONVERSION rather than e.g. 1/1 = 100% (R8: never manufacture a high conversion from noise).
    """
    row = metrics.get(player_id)
    if row is None or not _is_trusted(row):
        return DEFAULT_CONVERSION
    pk = _to_float(row.get("pk"))
    pkatt = _to_float(row.get("pkatt"))
    if pk is None or pkatt is None or pkatt < MIN_PKATT_FOR_CONVERSION or pkatt <= 0:
        return DEFAULT_CONVERSION
    return max(0.0, min(1.0, pk / pkatt))


# --------------------------------------------------------------------------- penalty_takers.csv

PENALTY_TAKERS_COLS = (
    "player_id",
    "team_iso3",
    "role",
    "p_taker",
    "conversion",
    "source",
)


@dataclass(frozen=True)
class PenaltyTakerRow:
    player_id: str
    team_iso3: str
    role: str
    p_taker: float | None  # primary 0.75 / backup 0.20; None for set_piece (not used as a pen prob)
    conversion: float
    source: str


def build_penalty_taker_rows(
    result: ResolveResult,
    takers: NationalTakers,
    metrics: Mapping[str, Mapping[str, object]],
) -> list[PenaltyTakerRow]:
    """PURE: turn resolved takers into penalty_takers.csv rows.

    p_taker = primary -> meta.p_taker_primary (0.75), backup -> meta.p_taker_backup (0.20). set_piece
    rows carry p_taker=None (not used as a penalty probability) but keep a conversion (for symmetry).
    One row per (player_id, role); if a player is BOTH a penalty taker and a set-piece taker, both rows
    are emitted (distinct roles). conversion is read from the player's TRUSTED metrics (pk/pkatt,
    pkatt>=3) else DEFAULT_CONVERSION.
    """
    rows: list[PenaltyTakerRow] = []
    seen: set[tuple[str, str]] = set()
    for r in result.resolved:
        key = (r.player_id, r.role)
        if key in seen:
            continue
        seen.add(key)
        if r.role == ROLE_PENALTY_PRIMARY:
            p_taker: float | None = takers.p_taker_primary
        elif r.role == ROLE_PENALTY_BACKUP:
            p_taker = takers.p_taker_backup
        else:
            p_taker = None  # set_piece: p_taker not a penalty probability
        rows.append(
            PenaltyTakerRow(
                player_id=r.player_id,
                team_iso3=r.team_iso3,
                role=r.role,
                p_taker=p_taker,
                conversion=conversion_for(r.player_id, metrics),
                source=FLAG_SOURCE,
            )
        )
    rows.sort(key=lambda x: (x.team_iso3, x.role, x.player_id))
    return rows


# --------------------------------------------------------------------------- players.csv flag regen


@dataclass(frozen=True)
class CuratedFlagReview:
    """One review row for a curated-driven flag applied to players.csv (the human confirm list)."""

    team_iso3: str
    player_id: str
    player_display: str
    position: str
    is_penalty_taker: bool
    is_set_piece_taker: bool
    roles: tuple[str, ...]  # the curated roles that drove the flags (e.g. penalty_primary, set_piece)
    setpiece_goals: float | None  # the TRUSTED measured set-piece goals (for the aerial-threat path)
    note: str = ""


def apply_curated_flags(
    players_rows: Sequence[Mapping[str, object]],
    result: ResolveResult,
    metrics: Mapping[str, Mapping[str, object]],
) -> tuple[list[dict[str, str]], list[CuratedFlagReview]]:
    """PURE: regenerate players.csv flags FROM the curated source (REPLACES the LLM-reasoned 'who').

    Flagging policy:
      - ``is_penalty_taker``  = True for a resolved penalty_primary OR penalty_backup.
      - ``is_set_piece_taker`` = True for a resolved free_kick/corner (set_piece) taker, OR for ANY
        player with TRUSTED metrics whose measured ``setpiece_goals`` >= MIN_SETPIECE_GOALS_SECONDARY
        (the genuine-aerial-threat secondary — penalties are NOT set-pieces, so this is a distinct
        open-play set-piece scorer signal).
      - ``flag_source`` = ``"national_curated"`` for every row that gets ANY flag from this pass
        (the VERIFIED grade GATING the fold-in); every other row is normalised to ``""``.

    ``position`` / ``position_source`` are NEVER touched (R8). Idempotent. Returns
    ``(updated_rows, review_records)``.
    """
    pen_pids: set[str] = set()
    setp_pids: set[str] = set()
    roles_by_pid: dict[str, set[str]] = {}
    for r in result.resolved:
        roles_by_pid.setdefault(r.player_id, set()).add(r.role)
        if r.role in PENALTY_ROLES:
            pen_pids.add(r.player_id)
        elif r.role == ROLE_SET_PIECE:
            setp_pids.add(r.player_id)

    # genuine-aerial-threat secondary: TRUSTED setpiece_goals >= floor (penalties excluded by design).
    aerial_pids: set[str] = set()
    for pid, row in metrics.items():
        if not _is_trusted(row):
            continue
        spg = _to_float(row.get("setpiece_goals"))
        if spg is not None and spg >= MIN_SETPIECE_GOALS_SECONDARY:
            aerial_pids.add(pid)

    review: list[CuratedFlagReview] = []
    updated: list[dict[str, str]] = []
    for row in players_rows:
        new_row = {str(k): ("" if v is None else str(v)) for k, v in row.items()}
        new_row.setdefault("flag_source", "")
        pid = str(row.get("player_id") or "").strip()

        is_pen = pid in pen_pids
        is_setp = pid in setp_pids or pid in aerial_pids
        if is_pen or is_setp:
            new_row["is_penalty_taker"] = "true" if is_pen else "false"
            new_row["is_set_piece_taker"] = "true" if is_setp else "false"
            new_row["flag_source"] = FLAG_SOURCE
            roles = set(roles_by_pid.get(pid, set()))
            mrow = metrics.get(pid)
            spg = _to_float(mrow.get("setpiece_goals")) if mrow and _is_trusted(mrow) else None
            note = ""
            if is_setp and pid not in setp_pids and pid in aerial_pids:
                roles.add("aerial_threat")
                note = "set-piece flag from TRUSTED measured setpiece_goals (genuine aerial threat)"
            review.append(
                CuratedFlagReview(
                    team_iso3=str(row.get("team_iso3") or "").strip(),
                    player_id=pid,
                    player_display=str(row.get("display") or "").strip(),
                    position=str(row.get("position") or "").strip(),
                    is_penalty_taker=is_pen,
                    is_set_piece_taker=is_setp,
                    roles=tuple(sorted(roles)),
                    setpiece_goals=spg,
                    note=note,
                )
            )
        else:
            new_row["is_penalty_taker"] = "false"
            new_row["is_set_piece_taker"] = "false"
            new_row["flag_source"] = ""
        updated.append(new_row)

    return updated, review


# --------------------------------------------------------------------------- penalty_takers.csv I/O


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6g}"


def emit_penalty_takers_csv(rows: Sequence[PenaltyTakerRow], path: str | Path | None = None) -> Path:
    """Write penalty_takers.csv. I/O. Returns the written path."""
    out = Path(path) if path else settings().static_dir / "penalty_takers.csv"
    lines = [",".join(PENALTY_TAKERS_COLS)]
    for r in rows:
        lines.append(
            ",".join(
                [
                    r.player_id,
                    r.team_iso3,
                    r.role,
                    _fmt(r.p_taker),
                    _fmt(r.conversion),
                    r.source,
                ]
            )
        )
    out.write_text("\n".join(lines) + "\n")
    log.info("national_takers.penalty_takers_written", csv=str(out), rows=len(rows))
    return out


__all__ = [
    "FLAG_SOURCE",
    "ROLE_PENALTY_PRIMARY",
    "ROLE_PENALTY_BACKUP",
    "ROLE_SET_PIECE",
    "PENALTY_ROLES",
    "DEFAULT_CONVERSION",
    "MIN_PKATT_FOR_CONVERSION",
    "MIN_SETPIECE_GOALS_SECONDARY",
    "PENALTY_TAKERS_COLS",
    "TakerEntry",
    "NationalTakers",
    "ResolvedTaker",
    "UnresolvedTaker",
    "ResolveResult",
    "PenaltyTakerRow",
    "CuratedFlagReview",
    "load_national_takers",
    "resolve_team_iso3",
    "resolve_takers",
    "conversion_for",
    "build_penalty_taker_rows",
    "emit_penalty_takers_csv",
    "apply_curated_flags",
]
