"""Load the WC2026 competition format from ``config/tournament_2026.yaml``.

Produces three things the Monte-Carlo needs:

1.  the 12 groups (A-L) of 4 teams (by *display* name as in the YAML),
2.  the host non-neutral map (Mexico->A, Canada->B, United States->D),
3.  the knockout bracket structure: the 16 R32 matches as a list of ``(slot_a, slot_b)`` slot
    templates that reference group placings (``"1A"`` = winner of group A, ``"2B"`` = runner-up of
    group B) and the eight third-placed entrants (``"3W1".."3W8"`` = the 8 best thirds, in seeded
    order), plus the single-elimination tree wiring R32 -> R16 -> QF -> SF -> Final.

Two pieces are MEDIUM-confidence and therefore **config-driven** so they can be corrected from the
FIFA Regulations PDF later, without touching code:

*   the group tiebreaker order (read from ``ScoringRules.standings_tiebreakers`` at simulate time);
*   the **Annex-C slotting** of the 8 best thirds: which *set of qualifying-third group-letters*
    maps to which R32 third-place slot. This is the single most important WP5-specific OPEN item.
    The default here is a deterministic, structurally-valid assignment (see ``ThirdsSlotting``); it
    is parameterizable via the YAML ``annex_c_slotting`` block (currently absent -> default used).

If the YAML is internally inconsistent we raise ``TournamentConfigError`` (no silent fallback).
"""

from __future__ import annotations

from pathlib import Path

import structlog
import yaml
from pydantic import BaseModel, ConfigDict
from scorito_contracts import Phase, get_settings

from .errors import TournamentConfigError

log = structlog.get_logger(__name__)

# The 12 group letters in WC2026.
GROUP_LETTERS: tuple[str, ...] = tuple("ABCDEFGHIJKL")
N_GROUPS = 12
GROUP_SIZE = 4
N_BEST_THIRDS = 8

# Ordered KO phases (R32 down to the Final). GROUP is excluded — this is the bracket only.
KO_PHASES: tuple[Phase, ...] = (Phase.R32, Phase.R16, Phase.QF, Phase.SF, Phase.FINAL)
# Number of matches per KO phase.
KO_PHASE_MATCHES: dict[Phase, int] = {
    Phase.R32: 16,
    Phase.R16: 8,
    Phase.QF: 4,
    Phase.SF: 2,
    Phase.FINAL: 1,
}


class TournamentFormat(BaseModel):
    """Parsed WC2026 format. Frozen; load via :func:`load_format`."""

    model_config = ConfigDict(frozen=True)

    groups: dict[str, tuple[str, ...]]  # "A" -> 4 team display names (YAML order)
    hosts: dict[str, str]  # team display name -> its group letter (non-neutral home group)
    deadline_utc: str
    r32_slots: tuple[tuple[str, str], ...]  # 16 R32 matches as slot templates ("1A","3W3"),...
    thirds_slotting: ThirdsSlotting

    def team_to_group(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for letter, teams in self.groups.items():
            for t in teams:
                out[t] = letter
        return out

    def all_teams(self) -> tuple[str, ...]:
        return tuple(t for letter in GROUP_LETTERS for t in self.groups[letter])

    def is_host(self, team: str) -> bool:
        return team in self.hosts

    def third_slot_opponent_group(self) -> dict[str, str]:
        """For each third-slot ("3Wk") in the R32, the GROUP letter of the team it is paired with.

        Derived from the R32 templates: e.g. if the match is ``("1A", "3W1")`` then ``3W1`` faces
        group A, so a third from group A must NOT be slotted into ``3W1``. A third-slot's opponent is
        always a winner ("1X") or runner-up ("2X") template, whose group letter is its 2nd char.
        """
        out: dict[str, str] = {}
        for a, b in self.r32_slots:
            for slot, opp in ((a, b), (b, a)):
                if slot.startswith("3W") and opp[0] in "12":
                    out[slot] = opp[1]
        return out


class ThirdsSlotting(BaseModel):
    """Annex-C slotting: map a qualifying-thirds *combination* to specific R32 third-place slots.

    The R32 has 8 slots that receive a third-placed team (the templates ``"3W1".."3W8"``). Exactly 8
    of the 12 third-placed teams qualify; *which* group's third goes to *which* slot depends on the
    set of 8 qualifying group-letters. FIFA's Annex-C is a 495-row table (C(12,8)). We do NOT have
    the verified table; instead we encode a **deterministic default** that is structurally valid and
    parameterizable:

    *   ``slot_group_letters`` lists, for slot index 0..7 ("3W1".."3W8"), the canonical group letter
        that "owns" that slot (the seeding order of the 8 best thirds).
    *   ``table`` (optional) is the explicit Annex-C mapping: ``frozenset(8 letters) -> tuple[8
        letters]`` giving, for that exact qualifying combination, the group letter assigned to each
        of the 8 slots in order. When a combination is in ``table`` it is used verbatim (and checked
        for same-group pairings); otherwise the default rule applies: assign the qualifying letters
        to slots in alphabetical order, then repair any pairing that would put a third against its
        OWN group's team (FIFA Annex-C guarantees no such clash). When no R32 opponent info is given
        the default stays pure-alphabetical (legacy).

    ``provisional=True`` -> a loud warning is emitted on load (mirrors the WP0 provisional gate).
    """

    model_config = ConfigDict(frozen=True)

    slot_group_letters: tuple[str, ...]  # len 8; the "3W1..3W8" owner letters (seeding hint)
    table: dict[frozenset[str], tuple[str, ...]] = {}
    provisional: bool = True

    def assign(
        self,
        qualifying_letters: list[str],
        slot_opponent_group: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Map slot template ("3W1".."3W8") -> the group letter whose third fills it.

        ``qualifying_letters`` is the set of 8 group letters whose third-placed team qualified.
        ``slot_opponent_group`` maps each third-slot ("3Wk") to the GROUP letter of the team it is
        paired with in the R32 (so a third is never placed against its own group's team — FIFA's real
        Annex-C guarantees this). Returns ``{"3W1": "A", "3W2": "C", ...}``.

        Raises ``TournamentConfigError`` if the count is not exactly 8, or if an explicit ``table``
        row would create a same-group R32 pairing, or if no self-pairing-free assignment exists.
        """
        if len(qualifying_letters) != N_BEST_THIRDS:
            raise TournamentConfigError(
                f"Annex-C slotting needs exactly {N_BEST_THIRDS} qualifying thirds; "
                f"got {len(qualifying_letters)}: {sorted(qualifying_letters)}"
            )
        slots = [f"3W{i + 1}" for i in range(N_BEST_THIRDS)]
        key = frozenset(qualifying_letters)
        if key in self.table:
            ordered = self.table[key]
            if len(ordered) != N_BEST_THIRDS or set(ordered) != key:
                raise TournamentConfigError(
                    f"Annex-C table row for {sorted(key)} is malformed: {ordered}"
                )
            mapping = {slots[i]: ordered[i] for i in range(N_BEST_THIRDS)}
            # An explicit (verified) table must not pair a third against its own group.
            if slot_opponent_group is not None:
                for slot, letter in mapping.items():
                    if slot_opponent_group.get(slot) == letter:
                        raise TournamentConfigError(
                            f"Annex-C table row for {sorted(key)} pairs group {letter}'s third "
                            f"against group {letter}'s own team (slot {slot})."
                        )
            return mapping
        # Default deterministic rule: assign qualifying letters to slots avoiding same-group
        # pairings. Without opponent info, fall back to alphabetical order (legacy behaviour).
        ordered_default = sorted(qualifying_letters)
        if slot_opponent_group is None:
            return {slots[i]: ordered_default[i] for i in range(N_BEST_THIRDS)}
        return _assign_avoiding_self_pairing(slots, ordered_default, slot_opponent_group)


def _assign_avoiding_self_pairing(
    slots: list[str],
    letters: list[str],
    slot_opponent_group: dict[str, str],
) -> dict[str, str]:
    """Assign each ``letter`` to a ``slot`` so no slot gets the letter of its R32 opponent group.

    Deterministic: tries letters in sorted order via backtracking and returns the first complete,
    self-pairing-free assignment (8 elements -> trivially fast). A valid assignment always exists
    when each slot forbids at most one distinct letter and there are >=2 slots (Hall's condition),
    so failure indicates an inconsistent format and raises ``TournamentConfigError``.
    """
    assignment: dict[str, str] = {}
    used: set[str] = set()

    def backtrack(i: int) -> bool:
        if i == len(slots):
            return True
        slot = slots[i]
        forbidden = slot_opponent_group.get(slot)
        for letter in letters:
            if letter in used or letter == forbidden:
                continue
            assignment[slot] = letter
            used.add(letter)
            if backtrack(i + 1):
                return True
            used.discard(letter)
            del assignment[slot]
        return False

    if not backtrack(0):
        raise TournamentConfigError(
            "No same-group-free Annex-C slotting exists for qualifying thirds "
            f"{sorted(letters)} given R32 opponents {slot_opponent_group}."
        )
    return assignment


def _default_r32_slots() -> tuple[tuple[str, str], ...]:
    """A structurally-valid default R32 bracket of 16 matches.

    Each match pairs a group winner / runner-up / best-third. The exact official pairings depend on
    the Annex-C table (OPEN), but ANY assignment that (a) uses each of the 24 1st/2nd slots exactly
    once, (b) uses each of the 8 third-place slots ("3W1".."3W8") exactly once, and (c) never pairs
    two teams from the same group in R32, is a legal single-elimination seeding. We use a simple,
    balanced default:

    *   8 matches pair a group winner vs a best-third  (1X vs 3Wk),
    *   8 matches pair a group winner vs a runner-up    (1X vs 2Y, X != Y).

    This guarantees all 12 winners + 12 runners-up + 8 thirds are placed exactly once (12 + 12 + 8 =
    32), no same-group R32 clash, and a complete tree. Override via YAML ``r32_slots`` for the
    verified Annex-C bracket.
    """
    thirds = [f"3W{i + 1}" for i in range(N_BEST_THIRDS)]  # 8
    first8 = GROUP_LETTERS[:N_BEST_THIRDS]  # A..H
    last4 = GROUP_LETTERS[N_BEST_THIRDS:]  # I,J,K,L

    slots: list[tuple[str, str]] = []
    # 8 matches: winners 1A..1H vs thirds 3W1..3W8 (thirds are from other groups -> no clash).
    for i in range(N_BEST_THIRDS):
        slots.append((f"1{first8[i]}", thirds[i]))
    # 4 matches: leftover winners 1I,1J,1K,1L vs runners-up cyclically shifted so groups never
    # collide (1I-2J, 1J-2K, 1K-2L, 1L-2I).
    for idx, g in enumerate(last4):
        partner = last4[(idx + 1) % len(last4)]
        slots.append((f"1{g}", f"2{partner}"))
    # 4 matches: the remaining runners-up 2A..2H paired off (distinct letters -> no clash).
    rem_runners = [f"2{g}" for g in first8]  # 2A..2H (8)
    for k in range(0, len(rem_runners), 2):
        slots.append((rem_runners[k], rem_runners[k + 1]))
    return tuple(slots)


def load_format(path: str | Path | None = None) -> TournamentFormat:
    """Parse ``config/tournament_2026.yaml`` into a validated :class:`TournamentFormat`.

    Raises ``TournamentConfigError`` on any structural inconsistency (no silent fix).
    """
    if path is None:
        path = get_settings().config_dir / "tournament_2026.yaml"
    p = Path(path)
    if not p.exists():
        raise TournamentConfigError(f"tournament_2026.yaml not found at {p}")
    try:
        raw = yaml.safe_load(p.read_text())
    except yaml.YAMLError as e:  # pragma: no cover - defensive
        raise TournamentConfigError(f"tournament_2026.yaml is not valid YAML: {e}") from e

    groups_raw = raw.get("groups")
    if not isinstance(groups_raw, dict):
        raise TournamentConfigError("tournament_2026.yaml: missing 'groups' mapping.")
    if set(groups_raw) != set(GROUP_LETTERS):
        raise TournamentConfigError(
            f"Expected groups {list(GROUP_LETTERS)}; got {sorted(groups_raw)}."
        )
    groups: dict[str, tuple[str, ...]] = {}
    seen: set[str] = set()
    for letter in GROUP_LETTERS:
        teams = groups_raw[letter]
        if not isinstance(teams, list) or len(teams) != GROUP_SIZE:
            raise TournamentConfigError(
                f"Group {letter} must have exactly {GROUP_SIZE} teams; got {teams!r}."
            )
        for t in teams:
            if t in seen:
                raise TournamentConfigError(f"Team {t!r} appears in more than one group.")
            seen.add(t)
        groups[letter] = tuple(teams)

    hosts_raw = raw.get("hosts", {})
    if not isinstance(hosts_raw, dict):
        raise TournamentConfigError("tournament_2026.yaml: 'hosts' must be a mapping.")
    hosts: dict[str, str] = {}
    for team, letter in hosts_raw.items():
        if letter not in groups:
            raise TournamentConfigError(f"Host {team!r} maps to unknown group {letter!r}.")
        if team not in groups[letter]:
            raise TournamentConfigError(
                f"Host {team!r} is not a member of its assigned group {letter!r}."
            )
        hosts[team] = letter

    deadline = raw.get("deadline", {}).get("group_phase_utc")
    if not deadline:
        raise TournamentConfigError("tournament_2026.yaml: missing deadline.group_phase_utc.")

    # R32 slot templates: from YAML if present, else the default balanced bracket.
    r32_raw = raw.get("r32_slots")
    if r32_raw is not None:
        if not isinstance(r32_raw, list) or len(r32_raw) != KO_PHASE_MATCHES[Phase.R32]:
            raise TournamentConfigError(
                f"r32_slots must list exactly {KO_PHASE_MATCHES[Phase.R32]} matches."
            )
        r32_slots = tuple((str(m[0]), str(m[1])) for m in r32_raw)
    else:
        r32_slots = _default_r32_slots()
    _validate_r32_slots(r32_slots)

    # Annex-C slotting block (optional -> default).
    slotting_raw = raw.get("annex_c_slotting", {}) or {}
    slot_owner = slotting_raw.get(
        "slot_group_letters", list(GROUP_LETTERS[:N_BEST_THIRDS])
    )
    if len(slot_owner) != N_BEST_THIRDS:
        raise TournamentConfigError(
            f"annex_c_slotting.slot_group_letters must have {N_BEST_THIRDS} entries."
        )
    table_raw = slotting_raw.get("table", {}) or {}
    table: dict[frozenset[str], tuple[str, ...]] = {}
    for combo_key, ordered in table_raw.items():
        letters = (
            list(combo_key) if isinstance(combo_key, (list, tuple)) else list(str(combo_key))
        )
        table[frozenset(letters)] = tuple(ordered)
    provisional = bool(slotting_raw.get("provisional", True))
    thirds_slotting = ThirdsSlotting(
        slot_group_letters=tuple(slot_owner), table=table, provisional=provisional
    )

    fmt = TournamentFormat(
        groups=groups,
        hosts=hosts,
        deadline_utc=str(deadline),
        r32_slots=r32_slots,
        thirds_slotting=thirds_slotting,
    )
    if thirds_slotting.provisional:
        log.warning(
            "tournament_format.annex_c_provisional",
            msg=(
                "Annex-C best-thirds slotting is PROVISIONAL (deterministic default). "
                "Verify against the FIFA Regulations PDF before trusting team-specific "
                "P(reach phase)/P(champion) on KO path difficulty."
            ),
        )
    log.info(
        "tournament_format.loaded",
        n_groups=len(groups),
        hosts=hosts,
        r32_matches=len(r32_slots),
    )
    return fmt


def _validate_r32_slots(r32_slots: tuple[tuple[str, str], ...]) -> None:
    """Assert the R32 slot templates form a legal seeding of all 32 entrants."""
    if len(r32_slots) != KO_PHASE_MATCHES[Phase.R32]:
        raise TournamentConfigError(
            f"R32 needs {KO_PHASE_MATCHES[Phase.R32]} matches; got {len(r32_slots)}."
        )
    all_slots: list[str] = [s for match in r32_slots for s in match]
    if len(all_slots) != 2 * KO_PHASE_MATCHES[Phase.R32]:
        raise TournamentConfigError("R32 slot count mismatch.")
    if len(set(all_slots)) != len(all_slots):
        dupes = sorted({s for s in all_slots if all_slots.count(s) > 1})
        raise TournamentConfigError(f"R32 slot templates reused: {dupes}.")
    expected = (
        {f"1{g}" for g in GROUP_LETTERS}
        | {f"2{g}" for g in GROUP_LETTERS}
        | {f"3W{i + 1}" for i in range(N_BEST_THIRDS)}
    )
    if set(all_slots) != expected:
        missing = sorted(expected - set(all_slots))
        extra = sorted(set(all_slots) - expected)
        raise TournamentConfigError(
            f"R32 slots do not cover the 32 entrants exactly. missing={missing} extra={extra}"
        )
    # No same-group winner/runner-up clash among 1X/2X templates.
    for a, b in r32_slots:
        if a[0] in "12" and b[0] in "12" and a[1] == b[1]:
            raise TournamentConfigError(
                f"R32 match pairs two teams from group {a[1]}: ({a}, {b})."
            )
