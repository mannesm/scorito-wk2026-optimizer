"""Curated penalty / set-piece E[goals] fold-in — the no-market pick-driver (ADR-0013).

THE GAP this closes: a verified national-team penalty-taking DEF/MID who plays outside the Big-5 (so
has NO Understat goal rate) AND has NO anytime-scorer market price gets a near-zero fallback E[goals]
and is invisible to selection — even though the 4:2:1 multiplier makes a penalty-taking defender one
of the highest-EV picks in the pool. The fold-in gives such a player an EXPLICIT penalty E[goals]:

    pen_e_goals = team_expected_pens_per_match * p_taker * conversion * n_phase_matches

read from ``data/static/penalty_takers.csv`` (the VERIFIED curated 'who' + measured conversion).

DOUBLE-COUNT SUPPRESSION (ADR-0011): when an anytime-scorer market price EXISTS for the player, the
market line ALREADY prices the penalty, so we DO NOT add — the fold-in fires ONLY in the MODEL-FALLBACK
branch (``GoalEstimate.backend == "fbref_xg"``). This is enforced structurally: ``PenaltyFoldinProvider``
wraps an inner ``EGoalsProvider`` and only augments a fallback estimate.

A small SET-PIECE (open-play) secondary is added for a set-piece taker with a TRUSTED measured
set-piece-goals record, but it is a fraction (< 1) of the SAME player's penalty term, so a penalty
contribution ALWAYS outranks an equal-base set-piece contribution and a set-piece-only player can never
flip above a penalty taker at the same base E[goals].

The gate is BOTH ``player.is_penalty_taker``/``is_set_piece_taker`` (the curated flag on the Player)
AND a matching ``penalty_takers.csv`` row (carrying ``source == "national_curated"``). PURE + offline.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import structlog
from scorito_contracts import Phase, Player

from .config import TopscorersSettings, get_topscorers_settings
from .errors import GoalEstimateError
from .interface import EGoalsProvider
from .types import GoalEstimate

log = structlog.get_logger(__name__)

# the provenance value penalty_takers.csv rows carry (must equal the curated flag grade in scorito_data).
NATIONAL_CURATED_SOURCE = "national_curated"
ROLE_PENALTY_PRIMARY = "penalty_primary"
ROLE_PENALTY_BACKUP = "penalty_backup"
ROLE_SET_PIECE = "set_piece"
_PENALTY_ROLES = frozenset({ROLE_PENALTY_PRIMARY, ROLE_PENALTY_BACKUP})


# --------------------------------------------------------------------------- the curated taker table


@dataclass(frozen=True)
class PenaltyTakerRecord:
    """One penalty_takers.csv row (the curated taker, with p_taker + measured conversion)."""

    player_id: str
    team_iso3: str
    role: str  # penalty_primary | penalty_backup | set_piece
    p_taker: float | None  # None for set_piece rows
    conversion: float
    source: str  # "national_curated"

    @property
    def is_penalty(self) -> bool:
        return self.role in _PENALTY_ROLES


@dataclass(frozen=True)
class PenaltyTakerTable:
    """The curated taker table, indexed by player_id. A player may hold BOTH a penalty + set_piece row."""

    by_player: Mapping[str, tuple[PenaltyTakerRecord, ...]]

    def penalty_record(self, player_id: str) -> PenaltyTakerRecord | None:
        """The player's penalty row (primary preferred over backup), or None."""
        recs = [r for r in self.by_player.get(player_id, ()) if r.is_penalty]
        if not recs:
            return None
        recs.sort(key=lambda r: 0 if r.role == ROLE_PENALTY_PRIMARY else 1)
        return recs[0]

    def setpiece_record(self, player_id: str) -> PenaltyTakerRecord | None:
        for r in self.by_player.get(player_id, ()):
            if r.role == ROLE_SET_PIECE:
                return r
        return None


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_penalty_takers(rows: Sequence[Mapping[str, object]]) -> PenaltyTakerTable:
    """PURE: build the indexed taker table from penalty_takers.csv dict rows.

    Raises ``GoalEstimateError`` on a row missing ``player_id`` / ``role`` / ``conversion`` (no silent
    failures — a malformed curated table must not silently disable the fold-in).
    """
    by_player: dict[str, list[PenaltyTakerRecord]] = {}
    for row in rows:
        pid = str(row.get("player_id") or "").strip()
        role = str(row.get("role") or "").strip()
        if not pid or not role:
            raise GoalEstimateError(f"penalty_takers row missing player_id/role: {dict(row)!r}")
        conv = _to_float(row.get("conversion"))
        if conv is None:
            raise GoalEstimateError(f"penalty_takers row for {pid!r} has no conversion.")
        by_player.setdefault(pid, []).append(
            PenaltyTakerRecord(
                player_id=pid,
                team_iso3=str(row.get("team_iso3") or "").strip(),
                role=role,
                p_taker=_to_float(row.get("p_taker")),
                conversion=conv,
                source=str(row.get("source") or "").strip(),
            )
        )
    return PenaltyTakerTable(by_player={k: tuple(v) for k, v in by_player.items()})


def load_penalty_takers(path: str | Path) -> PenaltyTakerTable:
    """Load penalty_takers.csv into a PenaltyTakerTable. I/O. Empty table if the file is absent."""
    p = Path(path)
    if not p.exists():
        log.info("penalty_foldin.no_table", path=str(p))
        return PenaltyTakerTable(by_player={})
    with p.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return parse_penalty_takers(rows)


# --------------------------------------------------------------------------- team-specific pen rate


def team_pen_rate_from_attack(
    team_attack: float,
    mean_attack: float,
    *,
    base: float,
    floor: float,
    cap: float,
) -> float:
    """PURE: scale the BASE pen-rate by a team's attacking dominance -> team E[penalties/match].

    A team that attacks more wins more penalties, so we scale ``base`` by ``team_attack / mean_attack``
    (the team's mean group-stage attacking expected goals over the all-team mean), clamped to
    ``[floor, cap]``:

        rate = base * clamp(team_attack / mean_attack, floor, cap)

    Result ~= ``base`` for an average team, higher for a dominant attack (ESP/FRA), lower for a weak
    one (TUN). ``mean_attack <= 0`` (degenerate / no grids) falls back to the unscaled ``base`` (the
    flat prior) — no silent divide-by-zero. The proxy ignores opponent-fouling / referee effects (v1).
    """
    if mean_attack <= 0.0:
        return base
    factor = team_attack / mean_attack
    factor = min(max(factor, floor), cap)
    return base * factor


def team_pen_rates(
    team_attack_by_iso3: Mapping[str, float],
    *,
    base: float,
    floor: float,
    cap: float,
) -> dict[str, float]:
    """PURE: per-team E[penalties/match] from per-team attacking expected goals (already extracted).

    ``team_attack_by_iso3`` is each team's mean group-stage attacking expected goals (e.g. the team's
    lambda averaged across its grids; the orchestration layer extracts it from the market grids — this
    helper stays orchestration-free so ``scorito_topscorers`` never imports it). Returns iso3 -> scaled
    rate via :func:`team_pen_rate_from_attack`. Empty input -> empty map (caller then uses the flat base).
    """
    if not team_attack_by_iso3:
        return {}
    mean_attack = sum(team_attack_by_iso3.values()) / len(team_attack_by_iso3)
    return {
        iso3: team_pen_rate_from_attack(atk, mean_attack, base=base, floor=floor, cap=cap)
        for iso3, atk in team_attack_by_iso3.items()
    }


# --------------------------------------------------------------------------- the fold-in (PURE)


def _team_pen_rate(
    team_iso3: str,
    settings: TopscorersSettings,
    team_pens_by_iso3: Mapping[str, float] | None,
) -> float:
    """The E[penalties/match] to use for a team: the per-team rate if supplied, else the flat base."""
    if team_pens_by_iso3 is not None and team_iso3 in team_pens_by_iso3:
        return team_pens_by_iso3[team_iso3]
    return settings.team_expected_pens_per_match


def penalty_e_goals(
    record: PenaltyTakerRecord,
    *,
    n_phase_matches: float,
    settings: TopscorersSettings,
    team_pens_by_iso3: Mapping[str, float] | None = None,
) -> float:
    """PURE: pen_e_goals = team_pen_rate * p_taker * conversion * n_phase_matches.

    ``team_pen_rate`` is the per-team E[penalties/match] from ``team_pens_by_iso3`` (keyed by the
    record's ``team_iso3``) when supplied, else the flat ``settings.team_expected_pens_per_match``
    (the v1 prior). A set_piece-only record (p_taker is None) has no penalty contribution -> 0.0.
    """
    if record.p_taker is None or not record.is_penalty:
        return 0.0
    rate = _team_pen_rate(record.team_iso3, settings, team_pens_by_iso3)
    return rate * record.p_taker * record.conversion * float(n_phase_matches)


def folded_estimate(
    player: Player,
    base: GoalEstimate,
    table: PenaltyTakerTable,
    *,
    n_phase_matches: float,
    settings: TopscorersSettings,
    setpiece_goals_by_id: Mapping[str, float] | None = None,
    team_pens_by_iso3: Mapping[str, float] | None = None,
) -> GoalEstimate:
    """PURE: add the curated penalty (+ small set-piece) E[goals] to a FALLBACK estimate.

    Suppression: if ``base.backend != "fbref_xg"`` (i.e. a MARKET price exists), return ``base``
    unchanged — the line already prices the penalty (ADR-0011). The fold-in fires ONLY on the
    MODEL-FALLBACK branch. The gate is ``player.is_penalty_taker`` AND a penalty_takers.csv penalty row
    whose ``source == "national_curated"``.

    The set-piece secondary (gated on ``player.is_set_piece_taker`` + a TRUSTED measured set-piece-goals
    record) is ALWAYS a strict fraction (< 1) of a penalty REFERENCE term: for a player who is ALSO a
    penalty taker it is ``setpiece_secondary_fraction * their own penalty add`` (so a player's set-piece
    bonus can never reach their own penalty contribution); for a set-piece-ONLY player it uses a small
    reference probability (``setpiece_ref_p_taker``, backup-level) so it can never reach a primary
    penalty taker's contribution. Hence a penalty contribution strictly outranks an equal-base
    set-piece one, and a set-piece-only player never flips above a penalty taker at equal base.
    """
    if not settings.enable_penalty_foldin:
        return base
    # DOUBLE-COUNT SUPPRESSION: a market price already prices the penalty — never add.
    if base.backend != "fbref_xg":
        return base

    pen_add = 0.0
    sp_add = 0.0
    pen_rec = table.penalty_record(player.player_id)
    has_pen = (
        player.is_penalty_taker
        and pen_rec is not None
        and pen_rec.source == NATIONAL_CURATED_SOURCE
    )
    if has_pen:
        assert pen_rec is not None  # narrowed by has_pen
        pen_add = penalty_e_goals(
            pen_rec,
            n_phase_matches=n_phase_matches,
            settings=settings,
            team_pens_by_iso3=team_pens_by_iso3,
        )

    sp_rec = table.setpiece_record(player.player_id)
    spg = (setpiece_goals_by_id or {}).get(player.player_id)
    if (
        player.is_set_piece_taker
        and sp_rec is not None
        and sp_rec.source == NATIONAL_CURATED_SOURCE
        and spg is not None
        and spg >= settings.setpiece_secondary_min_goals
    ):
        # Reference penalty term the secondary is a fraction of: the player's OWN penalty add when they
        # have one, else a small backup-level reference term using the set-piece row's conversion. Either
        # way the secondary is a strict fraction (< 1) of a penalty term -> always < a penalty add.
        if has_pen and pen_add > 0.0:
            ref_pen_term = pen_add
        else:
            sp_rate = _team_pen_rate(sp_rec.team_iso3, settings, team_pens_by_iso3)
            ref_pen_term = (
                sp_rate
                * settings.setpiece_ref_p_taker
                * sp_rec.conversion
                * float(n_phase_matches)
            )
        sp_add = settings.setpiece_secondary_fraction * ref_pen_term

    if pen_add <= 0.0 and sp_add <= 0.0:
        return base

    new_e = base.expected_goals + pen_add + sp_add
    log.info(
        "penalty_foldin.applied",
        player_id=player.player_id,
        team=player.team.iso3,
        base_e_goals=round(base.expected_goals, 4),
        pen_add=round(pen_add, 4),
        sp_add=round(sp_add, 4),
        new_e_goals=round(new_e, 4),
    )
    return GoalEstimate(
        expected_goals=new_e,
        backend=base.backend,  # still a fallback estimate (no market line was used)
        confidence=base.confidence,
        expected_matches=base.expected_matches,
        note=(base.note + f" + curated penalty fold-in (+{pen_add + sp_add:.3f})").strip(),
    )


# --------------------------------------------------------------------------- decorator provider


class PenaltyFoldinProvider:
    """Wrap an inner ``EGoalsProvider`` and ADD the curated penalty fold-in on FALLBACK estimates only.

    Construct per phase with the phase's ``n_phase_matches`` (GROUP = the team's scheduled group
    matches). For a player whose inner estimate is market-backed, the inner estimate passes through
    unchanged (suppression). For a fallback estimate of a VERIFIED curated penalty taker, the penalty
    (and small set-piece) E[goals] is added so the no-market penalty-taking DEF/MID can enter the slate.
    """

    def __init__(
        self,
        inner: EGoalsProvider,
        table: PenaltyTakerTable,
        *,
        n_phase_matches: float,
        settings: TopscorersSettings | None = None,
        setpiece_goals_by_id: Mapping[str, float] | None = None,
        team_pens_by_iso3: Mapping[str, float] | None = None,
    ) -> None:
        self._inner = inner
        self._table = table
        self._n = float(n_phase_matches)
        self._settings = settings or get_topscorers_settings()
        self._spg = setpiece_goals_by_id
        # iso3 -> team-specific E[penalties/match] (from the market grids' attacking dominance). When
        # None, the flat ``settings.team_expected_pens_per_match`` base is used for every team (v1 prior).
        self._team_pens = team_pens_by_iso3

    def estimate(self, player: Player, phase: Phase) -> GoalEstimate:
        base = self._inner.estimate(player, phase)
        return folded_estimate(
            player,
            base,
            self._table,
            n_phase_matches=self._n,
            settings=self._settings,
            setpiece_goals_by_id=self._spg,
            team_pens_by_iso3=self._team_pens,
        )


__all__ = [
    "NATIONAL_CURATED_SOURCE",
    "ROLE_PENALTY_PRIMARY",
    "ROLE_PENALTY_BACKUP",
    "ROLE_SET_PIECE",
    "PenaltyTakerRecord",
    "PenaltyTakerTable",
    "parse_penalty_takers",
    "load_penalty_takers",
    "penalty_e_goals",
    "team_pen_rate_from_attack",
    "team_pen_rates",
    "folded_estimate",
    "PenaltyFoldinProvider",
]
