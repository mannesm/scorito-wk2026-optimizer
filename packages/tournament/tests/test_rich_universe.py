"""RichUniverse substrate (WP9 / ADR-0012): the rich CRN tensor the joint optimizer scores.

These tests pin the two properties the whole optimizer relies on:

1.  **CRN equivalence** — ``simulate_one_rich`` and ``simulate_one`` driven by the same ``(seed, k)``
    produce a bit-identical champion / reached / group_rank. This is what lets us extend the existing
    forecast machinery to emit the rich detail without disturbing any aggregate result, and it is the
    no-drift guarantee that justifies ``simulate_one`` delegating to the rich path.
2.  **Recorded-detail correctness** — the realized group scorelines reconstruct each group's table and
    finishing order, and the per-team group goals equal the goals summed from those scorelines.
"""

from __future__ import annotations

from scorito_contracts import Phase
from scorito_tournament import RichUniverse, TeamStrength, TournamentFormat
from scorito_tournament.format_2026 import GROUP_LETTERS, GROUP_SIZE
from scorito_tournament.simulate import child_rng, simulate_one, simulate_one_rich


def _strengths(fmt: TournamentFormat) -> dict[str, TeamStrength]:
    return {t: TeamStrength.from_rating(0.0, sigma=0.2) for t in fmt.all_teams()}


def test_rich_matches_lean_under_crn(
    synthetic_format: TournamentFormat, tiebreakers: tuple[str, ...]
) -> None:
    """Universe #k from the rich path == the lean path on champion / reached / group_rank."""
    strengths = _strengths(synthetic_format)
    for k in range(25):
        lean = simulate_one(
            synthetic_format, strengths, tiebreakers, child_rng(7, k, True), rho=-0.13
        )
        rich = simulate_one_rich(
            synthetic_format, strengths, tiebreakers, child_rng(7, k, True), rho=-0.13
        )
        assert isinstance(rich, RichUniverse)
        assert rich.champion == lean.champion
        assert rich.reached == lean.reached
        assert rich.group_rank == lean.group_rank
        # to_sim_universe() round-trips to exactly the lean object
        assert rich.to_sim_universe() == lean


def test_rich_records_all_group_matches(
    synthetic_format: TournamentFormat, tiebreakers: tuple[str, ...]
) -> None:
    """All 72 group matches recorded once; tables cover A..L with 4 teams each in rank order."""
    rich = simulate_one_rich(
        synthetic_format, _strengths(synthetic_format), tiebreakers, child_rng(3, 0, True), rho=-0.13
    )
    # 12 groups x C(4,2)=6 = 72 group matches, each recorded exactly once (unordered pair unique/group).
    assert len(rich.group_results) == 72
    seen: set[frozenset[str]] = set()
    for home, away, hg, ag, group in rich.group_results:
        assert group in GROUP_LETTERS
        assert hg >= 0 and ag >= 0
        pair = frozenset({home, away})
        assert pair not in seen, "a group match was recorded twice"
        seen.add(pair)
    assert set(rich.group_tables) == set(GROUP_LETTERS)
    for letter in GROUP_LETTERS:
        order = rich.group_tables[letter]
        assert len(order) == GROUP_SIZE
        assert set(order) == set(synthetic_format.groups[letter])
        # group_rank agrees with the finishing order
        for pos, team in enumerate(order, start=1):
            assert rich.group_rank[team] == pos


def test_group_goals_equal_sum_of_scorelines(
    synthetic_format: TournamentFormat, tiebreakers: tuple[str, ...]
) -> None:
    """Per-team group goals == goals summed from the recorded scorelines (the topscorer input)."""
    rich = simulate_one_rich(
        synthetic_format, _strengths(synthetic_format), tiebreakers, child_rng(11, 4, True), rho=-0.13
    )
    recomputed: dict[str, int] = {t: 0 for t in synthetic_format.all_teams()}
    for home, away, hg, ag, _group in rich.group_results:
        recomputed[home] += hg
        recomputed[away] += ag
    assert rich.group_goals == recomputed
    # every team plays exactly 3 group matches -> appears in group_goals
    assert set(rich.group_goals) == set(synthetic_format.all_teams())


def test_recorded_table_reconstructs_points(
    synthetic_format: TournamentFormat, tiebreakers: tuple[str, ...]
) -> None:
    """Each group's recorded scorelines yield a points table whose top team leads the finishing order.

    A light internal-consistency check: the 1st-placed team (per ``group_tables``) must have >= the
    points of the 4th-placed team computed straight from the recorded scorelines (ties resolved by the
    verified chain are allowed, so we only assert the monotone points bound, not strict ordering).
    """
    rich = simulate_one_rich(
        synthetic_format, _strengths(synthetic_format), tiebreakers, child_rng(99, 1, True), rho=-0.13
    )
    by_group: dict[str, list[tuple[str, str, int, int]]] = {g: [] for g in GROUP_LETTERS}
    for home, away, hg, ag, group in rich.group_results:
        by_group[group].append((home, away, hg, ag))
    for letter in GROUP_LETTERS:
        pts: dict[str, int] = {t: 0 for t in synthetic_format.groups[letter]}
        for home, away, hg, ag in by_group[letter]:
            if hg > ag:
                pts[home] += 3
            elif ag > hg:
                pts[away] += 3
            else:
                pts[home] += 1
                pts[away] += 1
        order = rich.group_tables[letter]
        assert pts[order[0]] >= pts[order[-1]]


def test_rich_phase_set_valid(
    synthetic_format: TournamentFormat, tiebreakers: tuple[str, ...]
) -> None:
    """reached values are valid phases and exactly one champion reaches FINAL as the winner."""
    rich = simulate_one_rich(
        synthetic_format, _strengths(synthetic_format), tiebreakers, child_rng(5, 2, True), rho=-0.13
    )
    valid = {Phase.GROUP, Phase.R32, Phase.R16, Phase.QF, Phase.SF, Phase.FINAL}
    assert all(p in valid for p in rich.reached.values())
    assert rich.reached[rich.champion] == Phase.FINAL
