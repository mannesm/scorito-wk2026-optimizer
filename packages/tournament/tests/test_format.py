"""Format loading + Annex-C slotting + R32 structural validity tests."""

from __future__ import annotations

import pytest
from scorito_tournament import (
    GROUP_LETTERS,
    N_BEST_THIRDS,
    TournamentConfigError,
    load_format,
)
from scorito_tournament.format_2026 import (
    ThirdsSlotting,
    _default_r32_slots,
    _validate_r32_slots,
)


def test_load_real_wc2026_format() -> None:
    fmt = load_format()
    assert set(fmt.groups) == set(GROUP_LETTERS)
    for letter in GROUP_LETTERS:
        assert len(fmt.groups[letter]) == 4
    # 48 distinct teams.
    assert len(set(fmt.all_teams())) == 48
    # host non-neutrality.
    assert fmt.hosts == {"Mexico": "A", "Canada": "B", "United States": "D"}
    assert fmt.is_host("Mexico") and not fmt.is_host("Brazil")
    # deadline present.
    assert fmt.deadline_utc.startswith("2026-06-11")


def test_default_r32_is_structurally_valid() -> None:
    slots = _default_r32_slots()
    assert len(slots) == 16
    # exactly 32 distinct slot templates covering all 1X/2X/3Wk.
    all_slots = [s for m in slots for s in m]
    assert len(all_slots) == 32
    assert len(set(all_slots)) == 32
    expected = (
        {f"1{g}" for g in GROUP_LETTERS}
        | {f"2{g}" for g in GROUP_LETTERS}
        | {f"3W{i + 1}" for i in range(N_BEST_THIRDS)}
    )
    assert set(all_slots) == expected
    # no same-group winner/runner clash.
    for a, b in slots:
        if a[0] in "12" and b[0] in "12":
            assert a[1] != b[1]
    # validator accepts it.
    _validate_r32_slots(slots)


def test_r32_validation_rejects_duplicates() -> None:
    bad = list(_default_r32_slots())
    bad[0] = ("1A", "1A")  # duplicate + self-pair
    with pytest.raises(TournamentConfigError):
        _validate_r32_slots(tuple(bad))


def test_annex_c_default_slotting_three_combinations() -> None:
    slotting = ThirdsSlotting(slot_group_letters=tuple(GROUP_LETTERS[:8]), table={}, provisional=True)
    combos = [
        ["A", "B", "C", "D", "E", "F", "G", "H"],
        ["C", "D", "E", "F", "G", "H", "I", "J"],
        ["A", "C", "E", "G", "I", "K", "B", "L"],
    ]
    for combo in combos:
        assigned = slotting.assign(combo)
        assert len(assigned) == N_BEST_THIRDS
        # every slot 3W1..3W8 filled, each by a distinct qualifying letter from the combo.
        assert set(assigned) == {f"3W{i + 1}" for i in range(N_BEST_THIRDS)}
        assert set(assigned.values()) == set(combo)
        # deterministic: alphabetical assignment by default.
        assert [assigned[f"3W{i + 1}"] for i in range(N_BEST_THIRDS)] == sorted(combo)


def test_annex_c_explicit_table_row_used() -> None:
    combo = ["A", "B", "C", "D", "E", "F", "G", "H"]
    # explicit verified-style row: reverse order
    table = {frozenset(combo): tuple(reversed(combo))}
    slotting = ThirdsSlotting(
        slot_group_letters=tuple(GROUP_LETTERS[:8]), table=table, provisional=False
    )
    assigned = slotting.assign(combo)
    assert [assigned[f"3W{i + 1}"] for i in range(N_BEST_THIRDS)] == list(reversed(combo))


def test_annex_c_wrong_count_raises() -> None:
    slotting = ThirdsSlotting(slot_group_letters=tuple(GROUP_LETTERS[:8]), table={}, provisional=True)
    with pytest.raises(TournamentConfigError):
        slotting.assign(["A", "B", "C"])  # not 8


def test_annex_c_malformed_table_row_raises() -> None:
    combo = ["A", "B", "C", "D", "E", "F", "G", "H"]
    table = {frozenset(combo): ("A", "B")}  # too short
    slotting = ThirdsSlotting(
        slot_group_letters=tuple(GROUP_LETTERS[:8]), table=table, provisional=False
    )
    with pytest.raises(TournamentConfigError):
        slotting.assign(combo)


def _opponent_group_map() -> dict[str, str]:
    """The default R32's third-slot -> opponent group letter map (from the real format wiring)."""
    fmt = load_format()
    return fmt.third_slot_opponent_group()


def test_third_slot_opponent_group_derivation() -> None:
    fmt = load_format()
    opp = fmt.third_slot_opponent_group()
    # default bracket pairs 1A..1H with 3W1..3W8 -> 3W(k) faces group letter at index k-1 (A..H).
    assert opp == {f"3W{i + 1}": GROUP_LETTERS[i] for i in range(N_BEST_THIRDS)}


def test_default_slotting_never_pairs_third_with_own_group() -> None:
    """The bug: a group's OWN third must never be slotted against that group's winner.

    For EVERY 8-combination of qualifying thirds that includes a group whose own slot it would
    collide with, the opponent-aware default assignment must avoid the self-pairing.
    """
    import itertools

    opp = _opponent_group_map()  # 3Wk -> opponent group letter
    slotting = ThirdsSlotting(
        slot_group_letters=tuple(GROUP_LETTERS[:8]), table={}, provisional=True
    )
    # exhaustively over a representative sample of combinations (all that include 'A', plus a few).
    combos = [list(c) for c in itertools.combinations(GROUP_LETTERS, N_BEST_THIRDS) if "A" in c]
    for combo in combos[:200]:  # bounded but covers many self-collision cases
        mapping = slotting.assign(combo, opp)
        # every qualifying letter placed exactly once.
        assert set(mapping.values()) == set(combo)
        assert set(mapping) == {f"3W{i + 1}" for i in range(N_BEST_THIRDS)}
        # NO slot's assigned letter equals its R32 opponent group (the same-group clash).
        for slot, letter in mapping.items():
            assert opp.get(slot) != letter, (combo, slot, letter)


def _resolve_r32_teams(fmt, winners, runners, thirds_by_letter, qualifying_letters):
    """Reproduce the sim's R32 resolution to inspect the concrete pairings (for the invariant test)."""
    slot_to_letter = fmt.thirds_slotting.assign(
        qualifying_letters, fmt.third_slot_opponent_group()
    )

    def resolve(slot: str) -> str:
        if slot.startswith("1"):
            return winners[slot]
        if slot.startswith("2"):
            return runners[slot]
        return thirds_by_letter[slot_to_letter[slot]]

    return [(resolve(a), resolve(b)) for a, b in fmt.r32_slots]


def test_simulate_builds_no_same_group_r32_match() -> None:
    """End-to-end requirement: even when a group's OWN third qualifies, NO R32 match pairs a group
    winner with a third from the SAME group. We force group A's third to be the alphabetically-first
    qualifier (the exact case that triggered the bug: A's third would land in 3W1, paired with 1A)."""
    fmt = load_format()
    team_group = fmt.team_to_group()
    letters = list(GROUP_LETTERS)
    # concrete winners/runners/thirds keyed by template, using the real teams.
    winners = {f"1{lt}": fmt.groups[lt][0] for lt in letters}
    runners = {f"2{lt}": fmt.groups[lt][1] for lt in letters}
    thirds_by_letter = {lt: fmt.groups[lt][2] for lt in letters}

    # the 8 qualifying thirds INCLUDE group A (so A's third must be placed away from 1A's slot).
    qualifying_letters = ["A", "B", "C", "D", "E", "F", "G", "H"]
    pairings = _resolve_r32_teams(fmt, winners, runners, thirds_by_letter, qualifying_letters)
    assert len(pairings) == 16
    seen_teams = set()
    for ta, tb in pairings:
        assert ta != tb
        assert team_group[ta] != team_group[tb], (ta, tb, team_group[ta])  # NO same-group clash
        seen_teams.update([ta, tb])
    assert len(seen_teams) == 32  # complete legal seeding


def test_resolve_time_guard_raises_on_forced_same_group_pairing() -> None:
    """Defense-in-depth: a verified ``table`` row that self-pairs a third must RAISE, never build."""
    fmt = load_format()
    # explicit table row that DELIBERATELY puts group A's third into 3W1 (which faces 1A) -> illegal.
    bad_combo = list("ABCDEFGH")
    slotting = ThirdsSlotting(
        slot_group_letters=tuple(GROUP_LETTERS[:8]),
        table={frozenset(bad_combo): tuple(bad_combo)},  # 3W1<-A, 3W1 faces group A
        provisional=False,
    )
    with pytest.raises(TournamentConfigError):
        slotting.assign(bad_combo, fmt.third_slot_opponent_group())
