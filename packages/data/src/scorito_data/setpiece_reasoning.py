"""Set-piece / penalty threat flags by LLM REASONING over MEASURED metrics (Phase 2).

This REPLACES the rejected ``flag_enrichment`` approach (LLM recalling takers from memory). Here the
LLM is a REASONER, NEVER a fact source: it is given ONLY the per-player MEASURED numbers
(``data/static/player_setpiece_metrics.csv``, Phase 1) and asked to conclude, per NATIONAL team, who
the primary penalty taker and the set-piece / direct-free-kick goal threats are — citing the numbers.
The prompt forbids recall-from-memory and forbids guessing when no player has meaningful data.

Pipeline (mirrors flag_enrichment's split: pure functions + one impure live call):
  - ``build_team_dossier``  : assemble per-team MEASURED numbers for TRUSTED rows (conf >= 0.85);
                              players without trusted metrics are listed as "no club data".
  - ``reason_team_threats`` : the ONLY impure function — one LLM call per team, returns ReasonedFlags.
  - ``match_reasoned_to_player`` / ``apply_reasoned_flags`` : PURE — resolve names + set the flags,
                              stamp ``flag_source = "data+llm_reasoned"``, keep a review record.

R8 discipline: a wrong flag x the 4:2:1 multiplier can flip a topscorer EV up to 4x, so (a) only
TRUSTED metric rows feed the dossier, (b) the LLM is constrained to the supplied roster, (c) names are
resolved back conservatively (exact, then guarded fuzzy) and unresolved proposals are DROPPED, and
(d) positions are NEVER changed. No silent failures: a malformed envelope RAISES so the runner can
skip that team without corrupting others.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

from .dependencies import get_logger
from .errors import LLMError
from .llm import LLMClient
from .setpiece_metrics import TRUSTED_CONFIDENCE, normalize_name

log = get_logger(__name__)

# the reasoned roles the LLM may assign. penalty_primary/secondary -> is_penalty_taker;
# set_piece_goal_threat/fk_threat -> is_set_piece_taker (direct-FK goal threat is a set-piece threat).
ReasonedRole = Literal[
    "penalty_primary", "penalty_secondary", "set_piece_goal_threat", "fk_threat"
]
VALID_ROLES: frozenset[str] = frozenset(
    {"penalty_primary", "penalty_secondary", "set_piece_goal_threat", "fk_threat"}
)
PENALTY_ROLES: frozenset[str] = frozenset({"penalty_primary", "penalty_secondary"})
SET_PIECE_ROLES: frozenset[str] = frozenset({"set_piece_goal_threat", "fk_threat"})

# provenance stamp written to the players.csv ``flag_source`` column for rows we flag.
FLAG_SOURCE = "data+llm_reasoned"

# name-resolution acceptance floor (resolve a reasoned name back to a roster player_id). Below this we
# DROP the proposal rather than guess it onto the wrong player (R8).
FUZZY_THRESHOLD = 0.82
# a penalty_secondary is only ALSO flagged is_penalty_taker when the LLM is highly confident.
SECONDARY_HIGH_CONFIDENCE = 0.8


# --------------------------------------------------------------------------- dossier types


@dataclass(frozen=True)
class DossierPlayer:
    """One squad player's MEASURED line for the dossier (TRUSTED metrics only).

    ``has_data`` is False for players without a trusted metric row — they are still listed (so the
    LLM sees the full roster to constrain its choices) but carry NO numbers ("no club data").
    """

    player_id: str
    display: str
    position: str  # GK/DEF/MID/ATT
    has_data: bool
    club: str | None = None
    # measured numbers (None when has_data is False)
    pk: float | None = None  # penalty goals
    pkatt: float | None = None  # penalty attempts
    pen_goals: float | None = None
    fk_goals: float | None = None  # direct free-kick goals
    setpiece_goals: float | None = None
    gls: float | None = None  # total goals
    minutes: float | None = None


@dataclass(frozen=True)
class TeamDossier:
    """The MEASURED-numbers packet for one national team (input to the LLM reasoner)."""

    team_iso3: str
    team_display: str
    players: tuple[DossierPlayer, ...]

    @property
    def players_with_data(self) -> tuple[DossierPlayer, ...]:
        return tuple(p for p in self.players if p.has_data)


@dataclass(frozen=True)
class ReasonedFlag:
    """One LLM conclusion: a rostered player holds a taker/threat role, with cited reasoning."""

    player_display: str
    role: ReasonedRole
    confidence: float
    rationale: str = ""


# --------------------------------------------------------------------------- dossier assembly (PURE)


def _to_float(value: object) -> float | None:
    """Coerce a CSV/metric cell to float, treating blanks / NaN / None as missing."""
    if value is None:
        return None
    if isinstance(value, float):
        # pandas NaN: NaN != NaN
        return None if value != value else value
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
    """A metric row is TRUSTED iff it has an understat match AND clears TRUSTED_CONFIDENCE (>=0.85)."""
    conf = _to_float(row.get("match_confidence"))
    uid = row.get("understat_id")
    has_uid = uid is not None and str(uid).strip() != "" and _to_float(uid) is not None
    return has_uid and conf is not None and conf >= TRUSTED_CONFIDENCE


def build_team_dossier(
    team_iso3: str,
    team_display: str,
    squad_players: Sequence[tuple[str, str, str]],
    metrics: Mapping[str, Mapping[str, object]],
) -> TeamDossier:
    """PURE: assemble one team's MEASURED-numbers dossier from TRUSTED metric rows.

    ``squad_players`` is a sequence of ``(player_id, display, position)`` for the team (roster order
    preserved). ``metrics`` maps ``player_id`` -> the metric row (a Mapping, e.g. a CSV dict row).

    Only rows clearing TRUSTED_CONFIDENCE (>= 0.85) AND carrying an understat match contribute numbers
    — fuzzy / unmatched rows are DROPPED (their player is listed as "no club data"). The full roster is
    always listed so the LLM is hard-constrained to these names.
    """
    players: list[DossierPlayer] = []
    for pid, display, position in squad_players:
        row = metrics.get(pid)
        if row is not None and _is_trusted(row):
            club_raw = row.get("source_club")
            club = str(club_raw).strip() if club_raw not in (None, "") else None
            players.append(
                DossierPlayer(
                    player_id=pid,
                    display=display,
                    position=position,
                    has_data=True,
                    club=club,
                    pk=_to_float(row.get("pk")),
                    pkatt=_to_float(row.get("pkatt")),
                    pen_goals=_to_float(row.get("pen_goals")),
                    fk_goals=_to_float(row.get("fk_goals")),
                    setpiece_goals=_to_float(row.get("setpiece_goals")),
                    gls=_to_float(row.get("gls")),
                    minutes=_to_float(row.get("min")),
                )
            )
        else:
            players.append(
                DossierPlayer(
                    player_id=pid,
                    display=display,
                    position=position,
                    has_data=False,
                )
            )
    return TeamDossier(team_iso3=team_iso3, team_display=team_display, players=tuple(players))


def _fmt_num(value: float | None) -> str:
    """Format a measured number for the prompt: drop trailing .0; '-' for missing."""
    if value is None:
        return "-"
    if value == int(value):
        return str(int(value))
    return f"{value:g}"


def _dossier_player_line(p: DossierPlayer) -> str:
    """One MEASURED-numbers line for the prompt (the LLM reasons ONLY from these)."""
    if not p.has_data:
        return f"- {p.display} ({p.position}): no club data"
    club = p.club or "?"
    return (
        f"- {p.display} ({p.position}, {club}): "
        f"pen_goals={_fmt_num(p.pen_goals)}, pen_attempts={_fmt_num(p.pkatt)}, "
        f"direct_fk_goals={_fmt_num(p.fk_goals)}, set_piece_goals={_fmt_num(p.setpiece_goals)}, "
        f"total_goals={_fmt_num(p.gls)}, minutes={_fmt_num(p.minutes)}"
    )


# --------------------------------------------------------------------------- prompt (PURE)


_SYSTEM_PROMPT = (
    "You are a football analyst. You will be given a national team's World Cup squad together with "
    "each player's MEASURED club-season statistics (penalty goals, penalty attempts, direct "
    "free-kick goals, set-piece goals, total goals, minutes). "
    "Your job is to REASON STRICTLY FROM THESE SUPPLIED NUMBERS — plus each player's listed position "
    "— to conclude, for THIS NATIONAL TEAM:\n"
    "  (a) the primary penalty taker (and, if the numbers support one, a secondary penalty taker),\n"
    "  (b) the players who are set-piece or direct-free-kick GOAL threats.\n"
    "HARD RULES:\n"
    "1. Reason ONLY from the measured numbers and positions provided below. Do NOT use any outside "
    "knowledge or memory about who takes penalties — if a player has no numbers, you know nothing "
    "about him. Never invent a statistic.\n"
    "2. The club penalty taker is USUALLY but NOT ALWAYS the national-team penalty taker; when you "
    "infer the national taker from a club penalty record, say so and reflect the uncertainty in your "
    "confidence.\n"
    "3. If NO player has meaningful penalty data (no penalty attempts / penalty goals anywhere on the "
    "roster), return NO penalty taker rather than guessing. The same goes for set-piece threats.\n"
    "4. Choose ONLY players from the supplied roster; copy each name EXACTLY as written. Never rename "
    "or invent a player.\n"
    "5. confidence is your calibrated probability in [0,1] that this player actually holds that role "
    "for the national team, given ONLY the supplied numbers.\n"
    "6. Every rationale MUST cite the specific measured numbers you used (e.g. "
    "'4 penalty goals on 5 attempts').\n"
    'Respond with a single JSON object: {"flags": [{"player": "<exact name>", '
    '"role": "penalty_primary"|"penalty_secondary"|"set_piece_goal_threat"|"fk_threat", '
    '"confidence": <0..1>, "rationale": "<cite the numbers>"}]}. '
    "Return at most one penalty_primary and at most one penalty_secondary; you may return several "
    'set-piece / free-kick threats. If you are unsure for every role, return {"flags": []}.'
)


def build_reasoning_prompt(dossier: TeamDossier) -> list[dict[str, str]]:
    """PURE: build the chat messages for one team from its MEASURED-numbers dossier.

    The user message lists the FULL roster (so the model is hard-constrained to those names) with the
    measured numbers inline. Players without trusted metrics are shown as "no club data" so the model
    can see they are options but has no statistic to reason from. ``player_id`` is never shown.
    """
    if not dossier.players:
        raise LLMError(
            f"Cannot build a reasoning prompt for {dossier.team_display!r} with an empty roster."
        )
    roster_lines = "\n".join(_dossier_player_line(p) for p in dossier.players)
    n_with_data = len(dossier.players_with_data)
    user = (
        f"National team: {dossier.team_display}\n"
        f"Squad ({len(dossier.players)} players; {n_with_data} have measured club statistics). "
        "You may ONLY choose from these players:\n"
        f"{roster_lines}\n\n"
        "Reason from the numbers above and return the JSON object described in the instructions. "
        'If no player has meaningful penalty/set-piece data, return {"flags": []}.'
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# --------------------------------------------------------------------------- parsing (PURE)


def parse_reasoning_response(obj: Mapping[str, object]) -> list[ReasonedFlag]:
    """PURE: turn a parsed JSON object into a list of ReasonedFlag.

    Raises LLMError on a malformed envelope (no ``flags`` list) so the caller can cleanly skip the
    team. Individual malformed entries (bad role, non-numeric confidence, missing name) are SKIPPED
    with a log line — a single bad row never fails the whole team.
    """
    flags_raw = obj.get("flags")
    if not isinstance(flags_raw, list):
        raise LLMError(
            "LLM reasoning response missing a 'flags' list "
            f"(keys: {sorted(obj.keys()) if isinstance(obj, dict) else type(obj).__name__})."
        )
    out: list[ReasonedFlag] = []
    for entry in flags_raw:
        if not isinstance(entry, dict):
            log.warning("setpiece_reasoning.skip_flag", reason="not_an_object", entry=str(entry))
            continue
        name = entry.get("player") or entry.get("player_display") or entry.get("display")
        role = entry.get("role")
        conf = entry.get("confidence")
        rationale = entry.get("rationale") or entry.get("reasoning") or ""
        if not isinstance(name, str) or not name.strip():
            log.warning("setpiece_reasoning.skip_flag", reason="no_name", entry=str(entry))
            continue
        if role not in VALID_ROLES:
            log.warning("setpiece_reasoning.skip_flag", reason="bad_role", role=str(role))
            continue
        try:
            conf_f = float(conf)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            log.warning("setpiece_reasoning.skip_flag", reason="bad_confidence", value=str(conf))
            continue
        conf_f = max(0.0, min(1.0, conf_f))
        out.append(
            ReasonedFlag(
                player_display=name.strip(),
                role=role,  # type: ignore[arg-type]  # narrowed by VALID_ROLES check
                confidence=conf_f,
                rationale=str(rationale)[:400],
            )
        )
    return out


# --------------------------------------------------------------------------- live call (IMPURE)


def reason_team_threats(dossier: TeamDossier, *, client: LLMClient) -> list[ReasonedFlag]:
    """Ask the LLM to REASON over ONE team's MEASURED numbers and return taker/threat flags.

    Exactly one LLM call. Raises LLMError on a transport/parse failure so the runner can skip this
    team without corrupting others. The LLM reasons ONLY from the supplied measured numbers (the
    prompt forbids recall-from-memory).
    """
    messages = build_reasoning_prompt(dossier)
    obj = client.chat_json(messages, json_mode=True)
    flags = parse_reasoning_response(obj)
    log.info(
        "setpiece_reasoning.reasoned",
        team=dossier.team_iso3,
        n_with_data=len(dossier.players_with_data),
        n_flags=len(flags),
    )
    return flags


# --------------------------------------------------------------------------- name resolution (PURE)


def match_reasoned_to_player(
    flag: ReasonedFlag,
    roster: Sequence[tuple[str, str, str]],
) -> str | None:
    """Resolve an LLM-reasoned player name back to a ``player_id`` in ``roster``.

    Reuses the metric crosswalk's accent/case-folding ``normalize_name`` for the exact pass, then a
    guarded difflib fuzzy match over the team roster only. Returns ``None`` (and logs) if nothing
    clears ``FUZZY_THRESHOLD`` — an invented / unresolvable name is DROPPED, never guessed onto the
    wrong player (R8).
    """
    target = normalize_name(flag.player_display)
    if not target:
        return None
    by_norm = {normalize_name(display): pid for pid, display, _pos in roster}
    if target in by_norm:
        return by_norm[target]

    best_pid: str | None = None
    best_score = 0.0
    for pid, display, _pos in roster:
        score = SequenceMatcher(None, target, normalize_name(display)).ratio()
        if score > best_score:
            best_score = score
            best_pid = pid
    if best_pid is not None and best_score >= FUZZY_THRESHOLD:
        return best_pid

    log.warning(
        "setpiece_reasoning.unresolved",
        proposed=flag.player_display,
        best_score=round(best_score, 3),
    )
    return None


# --------------------------------------------------------------------------- apply flags (PURE)


@dataclass(frozen=True)
class ReasonedReviewRecord:
    """One human-review row for a reasoned flag that was applied (the user's confirm list)."""

    team_iso3: str
    player_id: str
    player_display: str
    position: str
    role: ReasonedRole
    confidence: float
    is_penalty_taker: bool
    is_set_piece_taker: bool
    rationale: str
    # the MEASURED numbers that justified the flag (for the review md / spot-check)
    club: str | None = None
    pen_goals: float | None = None
    pkatt: float | None = None
    fk_goals: float | None = None
    setpiece_goals: float | None = None
    gls: float | None = None
    minutes: float | None = None


def apply_reasoned_flags(
    players_rows: Sequence[Mapping[str, object]],
    flags: Mapping[str, list[ReasonedFlag]],
    *,
    metrics: Mapping[str, Mapping[str, object]] | None = None,
    min_confidence: float = 0.6,
) -> tuple[list[dict[str, str]], list[ReasonedReviewRecord]]:
    """PURE: apply reasoned flags to players.csv rows. No I/O, no LLM.

    ``players_rows`` are dict rows in the players.csv schema. ``flags`` maps ``player_id`` ->
    resolved ReasonedFlags (already name-resolved by ``match_reasoned_to_player``). ``metrics`` (the
    consumer metric table, keyed by player_id) is OPTIONAL and used only to attach the cited measured
    numbers to the review record.

    Flagging policy (only at/above ``min_confidence``):
      - ``penalty_primary``         -> is_penalty_taker = true
      - ``penalty_secondary``       -> is_penalty_taker = true ONLY if conf >= SECONDARY_HIGH_CONFIDENCE
      - ``set_piece_goal_threat``   -> is_set_piece_taker = true
      - ``fk_threat``               -> is_set_piece_taker = true (a direct-FK goal threat IS set-piece)
    Flagged rows get ``flag_source = "data+llm_reasoned"``; every other row is normalised to
    ``flag_source = ""``. ``position`` / ``position_source`` are NEVER touched. Returns
    ``(updated_rows, review_records)``.

    Idempotent: re-running with the same flags on already-enriched rows yields identical output.
    """
    review: list[ReasonedReviewRecord] = []
    updated: list[dict[str, str]] = []
    metrics = metrics or {}

    for row in players_rows:
        new_row = {str(k): ("" if v is None else str(v)) for k, v in row.items()}
        new_row.setdefault("flag_source", "")
        pid = str(row.get("player_id") or "").strip()

        pen = False
        setp = False
        applied: list[tuple[ReasonedRole, float, str]] = []
        for flag in flags.get(pid, []):
            if flag.confidence < min_confidence:
                continue
            if flag.role == "penalty_primary":
                pen = True
            elif flag.role == "penalty_secondary":
                if flag.confidence >= SECONDARY_HIGH_CONFIDENCE:
                    pen = True
            elif flag.role in SET_PIECE_ROLES:
                setp = True
            applied.append((flag.role, flag.confidence, flag.rationale))

        if pen or setp:
            new_row["is_penalty_taker"] = "true" if pen else "false"
            new_row["is_set_piece_taker"] = "true" if setp else "false"
            new_row["flag_source"] = FLAG_SOURCE
            metric_row = metrics.get(pid)
            for role, conf, rationale in applied:
                review.append(
                    _make_review(row, role, conf, rationale, pen, setp, metric_row)
                )
        else:
            new_row["flag_source"] = ""

        updated.append(new_row)

    return updated, review


def _make_review(
    row: Mapping[str, object],
    role: ReasonedRole,
    conf: float,
    rationale: str,
    pen: bool,
    setp: bool,
    metric_row: Mapping[str, object] | None,
) -> ReasonedReviewRecord:
    """Build one review record, attaching the cited measured numbers when available. PURE helper."""
    m = metric_row or {}
    club_raw = m.get("source_club")
    return ReasonedReviewRecord(
        team_iso3=str(row.get("team_iso3") or "").strip(),
        player_id=str(row.get("player_id") or "").strip(),
        player_display=str(row.get("display") or "").strip(),
        position=str(row.get("position") or "").strip(),
        role=role,
        confidence=conf,
        is_penalty_taker=pen,
        is_set_piece_taker=setp,
        rationale=rationale,
        club=str(club_raw).strip() if club_raw not in (None, "") else None,
        pen_goals=_to_float(m.get("pen_goals")),
        pkatt=_to_float(m.get("pkatt")),
        fk_goals=_to_float(m.get("fk_goals")),
        setpiece_goals=_to_float(m.get("setpiece_goals")),
        gls=_to_float(m.get("gls")),
        minutes=_to_float(m.get("min")),
    )


# --------------------------------------------------------------------------- serialisation helpers


def flags_as_json(flags: Sequence[ReasonedFlag]) -> str:
    """Serialise reasoned flags for cache/audit. PURE."""
    return json.dumps(
        [
            {
                "player": f.player_display,
                "role": f.role,
                "confidence": f.confidence,
                "rationale": f.rationale,
            }
            for f in flags
        ],
        ensure_ascii=False,
    )


__all__ = [
    "ReasonedRole",
    "VALID_ROLES",
    "PENALTY_ROLES",
    "SET_PIECE_ROLES",
    "FLAG_SOURCE",
    "FUZZY_THRESHOLD",
    "SECONDARY_HIGH_CONFIDENCE",
    "DossierPlayer",
    "TeamDossier",
    "ReasonedFlag",
    "ReasonedReviewRecord",
    "build_team_dossier",
    "build_reasoning_prompt",
    "parse_reasoning_response",
    "reason_team_threats",
    "match_reasoned_to_player",
    "apply_reasoned_flags",
    "flags_as_json",
]
