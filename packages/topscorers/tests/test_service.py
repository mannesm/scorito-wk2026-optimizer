"""Selection: count-from-rules, EV sort, R8 drop, diversification, fallback, provisional gate."""

from __future__ import annotations

import math

import pytest
import structlog
from scorito_contracts import Confidence, Phase, Position
from scorito_topscorers.config import TopscorersSettings
from scorito_topscorers.errors import (
    NoCandidatesError,
    PositionUnverifiedError,
    ProvisionalRuleError,
)
from scorito_topscorers.interface import TopscorerSelector
from scorito_topscorers.service import (
    MarketEGoalsProvider,
    TopscorerService,
    pick_topscorers,
    rank_candidates,
)
from scorito_topscorers.types import GoalEstimate, TeamXGContext

from .conftest import player, scorer_snapshot, team


class _FixedProvider:
    """Deterministic EGoalsProvider: per-player E[goals | phase] from a dict (no odds)."""

    def __init__(self, by_id: dict[str, float]) -> None:
        self._by_id = by_id

    def estimate(self, player, phase) -> GoalEstimate:  # noqa: ANN001
        return GoalEstimate(
            expected_goals=self._by_id.get(player.player_id, 0.0),
            backend="market",
            confidence=Confidence.VERIFIED,
        )


def _roster(fav, other):
    return [
        player("a1", "Striker A1", fav, Position.ATT),
        player("a2", "Striker A2", fav, Position.ATT),
        player("d1", "Pen Def", fav, Position.DEF, pen=True),
        player("m1", "Set Mid", fav, Position.MID, setp=True),
        player("a3", "Striker B1", other, Position.ATT),
        player("d2", "Def B2", other, Position.DEF, pen=True),
        player("m2", "Mid B3", other, Position.MID, setp=True),
        player("a4", "Striker B4", other, Position.ATT),
    ]


@pytest.mark.parametrize(
    ("phase", "expected_count"),
    [(Phase.GROUP, 6), (Phase.R32, 4), (Phase.QF, 4)],
)
def test_count_from_rules(real_rules, fav, other, phase, expected_count) -> None:
    cands = _roster(fav, other)
    egp = _FixedProvider({p.player_id: 0.6 for p in cands})
    settings = TopscorersSettings(enforce_team_diversification=False)
    picks = pick_topscorers(phase, cands, real_rules, e_goals_provider=egp, settings=settings)
    assert len(picks) == expected_count
    assert all(p.phase is phase for p in picks)


def test_picks_sorted_by_ev_desc(real_rules, fav, other) -> None:
    cands = _roster(fav, other)
    # give each a distinct goal rate so EV ordering is unambiguous
    egp = _FixedProvider(
        {"a1": 0.9, "a2": 0.8, "d1": 0.5, "m1": 0.55, "a3": 0.4, "d2": 0.45, "m2": 0.5, "a4": 0.3}
    )
    settings = TopscorersSettings(enforce_team_diversification=False)
    picks = pick_topscorers(Phase.GROUP, cands, real_rules, e_goals_provider=egp, settings=settings)
    evs = [p.expected_points for p in picks]
    assert evs == sorted(evs, reverse=True)


def test_ev_invariant_holds_per_pick(real_rules, fav, other) -> None:
    """AC#2: pick.expected_points == expected_goals * per_goal[position]."""
    cands = _roster(fav, other)
    egp = _FixedProvider({p.player_id: 0.5 for p in cands})
    picks = pick_topscorers(
        Phase.GROUP, cands, real_rules,
        e_goals_provider=egp, settings=TopscorersSettings(enforce_team_diversification=False),
    )
    for p in picks:
        expected = p.expected_goals * real_rules.per_goal_points(Phase.GROUP, p.player.position)
        assert math.isclose(p.expected_points, expected, rel_tol=1e-12)


def test_the_edge_def_outranks_striker_in_selection(real_rules, rules_64_32_16, fav) -> None:
    """AC#4 end-to-end: a pen DEF with a lower goal rate outranks the star ATT, both scales."""
    striker = player("st", "Star Striker", fav, Position.ATT)
    pen_def = player("pd", "Penalty Defender", fav, Position.DEF, pen=True)
    egp = _FixedProvider({"st": 0.9, "pd": 0.5})  # DEF: 0.5*32=16 > ATT: 0.9*8=7.2
    for rules in (real_rules, rules_64_32_16):
        picks = pick_topscorers(
            Phase.GROUP, [striker, pen_def], rules,
            e_goals_provider=egp, settings=TopscorersSettings(enforce_team_diversification=False),
        )
        assert picks[0].player.player_id == "pd"
        assert picks[0].expected_points > picks[1].expected_points


def test_r8_floor_drops_zero_goal_keeper(real_rules, fav, backup_gk) -> None:
    striker = player("st", "Star Striker", fav, Position.ATT)
    pen_def = player("pd", "Penalty Defender", fav, Position.DEF, pen=True)
    egp = _FixedProvider({"st": 0.9, "pd": 0.5, "p-gk": 0.0})  # keeper at 0 E[goals]
    settings = TopscorersSettings(
        min_expected_goals_phase=0.15, enforce_team_diversification=False
    )
    picks = pick_topscorers(
        Phase.GROUP, [striker, pen_def, backup_gk], real_rules,
        e_goals_provider=egp, settings=settings,
    )
    ids = {p.player.player_id for p in picks}
    assert "p-gk" not in ids  # the high-multiplier non-scorer is dropped by the floor


def test_default_prior_keeper_dropped_by_r8_guard(real_rules, fav, backup_gk) -> None:
    """R8 (fix): a no-quote keeper using the POSITION-AWARE default prior -> ~0 -> dropped.

    Previously the flat 0.10/match prior * 3 = 0.30 cleared the 0.15 floor, handing the no-info
    keeper the 4x GK multiplier — the exact degenerate pick R8 must block. The position-aware GK
    prior (0.0) now drops it.
    """
    striker = player("st", "Star Striker", fav, Position.ATT)
    pen_def = player("pd", "Penalty Defender", fav, Position.DEF, pen=True)
    # No odds. The keeper has NO info -> default position-aware GK prior (0.0). The pen-taking DEF
    # carries explicit info (a known penalty taker), so it gets an explicit prior. The striker uses
    # its position-aware ATT default (0.12/match * 3 = 0.36, clears the floor).
    egp = MarketEGoalsProvider(
        snapshots_by_team=None, group_match_count=3, priors={"pd": 0.2}
    )
    settings = TopscorersSettings(enforce_team_diversification=False)  # default floor 0.15
    picks = pick_topscorers(
        Phase.GROUP, [striker, pen_def, backup_gk], real_rules,
        e_goals_provider=egp, settings=settings,
    )
    ids = {p.player.player_id for p in picks}
    assert "p-gk" not in ids  # default-prior keeper (E[goals]=0) dropped by the R8 floor
    # the real scoring threats survive
    assert {"st", "pd"} <= ids


def test_gk_with_modest_scorer_odds_not_picked_over_attackers(real_rules, fav, other) -> None:
    """R8 LIVE FAILURE: a GK with a modest/noisy scorer line must NOT top the slate.

    Reproduces the Joan Garcia / Diogo Costa case: a keeper credited with E[goals]=0.15 would, under
    the old flat 0.15 floor, score 0.15 x 32 = 4.8 EV and rank above real strikers. With GK in
    exclude_positions (default), the keeper is excluded entirely and never appears.
    """
    keeper = player("gk", "Joan Garcia", fav, Position.GK)
    strikers = [
        player(f"a{i}", f"Striker {i}", (fav if i % 2 else other), Position.ATT)
        for i in range(6)
    ]
    # keeper gets a non-trivial line; strikers a realistic E[goals]
    egp = _FixedProvider({"gk": 0.15, **{f"a{i}": 0.55 for i in range(6)}})
    settings = TopscorersSettings(enforce_team_diversification=False)
    rows = rank_candidates(
        Phase.GROUP, [keeper, *strikers], real_rules, e_goals_provider=egp, settings=settings
    )
    gk_row = next(r for r in rows if r.player.player_id == "gk")
    assert gk_row.excluded is True and gk_row.selectable is False
    picks = pick_topscorers(
        Phase.GROUP, [keeper, *strikers], real_rules, e_goals_provider=egp, settings=settings
    )
    ids = {p.player.player_id for p in picks}
    assert "gk" not in ids  # GK never picked over real attackers
    # and a GK does NOT top the slate
    assert picks[0].player.position is not Position.GK


def test_penalty_def_with_strong_odds_still_picked(real_rules, fav, other) -> None:
    """KEEP THE EDGE: a penalty-taking DEF with strong scorer odds clears the DEF floor and is picked.

    The position-aware DEF floor (0.45) excludes noisy DEF lines but a real, strong DEF scorer
    (E[goals]=0.6 over the phase) clears it and beats the strikers on EV (0.6 x 32 = 19.2 > 0.6 x 8).
    """
    pen_def = player("pd", "Penalty Defender", fav, Position.DEF, pen=True)
    strikers = [
        player(f"a{i}", f"Striker {i}", other, Position.ATT) for i in range(6)
    ]
    egp = _FixedProvider({"pd": 0.6, **{f"a{i}": 0.7 for i in range(6)}})
    settings = TopscorersSettings(enforce_team_diversification=False)
    picks = pick_topscorers(
        Phase.GROUP, [pen_def, *strikers], real_rules, e_goals_provider=egp, settings=settings
    )
    ids = {p.player.player_id for p in picks}
    assert "pd" in ids  # the strong-odds penalty DEF is still selectable
    assert picks[0].player.player_id == "pd"  # and tops the slate on EV (the EDGE)


def test_position_aware_floors_honored(real_rules, fav) -> None:
    """A DEF below the DEF floor is dropped while a MID/ATT at the same E[goals] survive."""
    deff = player("d", "Noisy Def", fav, Position.DEF, pen=True)
    mid = player("m", "Set Mid", fav, Position.MID, setp=True)
    att = player("a", "Striker", fav, Position.ATT)
    egp = _FixedProvider({"d": 0.30, "m": 0.30, "a": 0.30})  # DEF floor 0.45 > 0.30; MID/ATT < 0.30
    settings = TopscorersSettings(enforce_team_diversification=False)
    rows = {
        r.player.player_id: r
        for r in rank_candidates(
            Phase.GROUP, [deff, mid, att], real_rules, e_goals_provider=egp, settings=settings
        )
    }
    assert rows["d"].selectable is False  # DEF below its 0.45 floor -> dropped
    assert rows["m"].selectable is True  # MID above its 0.20 floor
    assert rows["a"].selectable is True  # ATT above its 0.15 floor
    assert rows["d"].floor_used == 0.45
    assert rows["m"].floor_used == 0.20
    assert rows["a"].floor_used == 0.15


def test_spot_check_logs_top_ranking(real_rules, fav, other) -> None:
    """R8 watch-list: rank_candidates logs the top ~30 with (player, position, E[goals], EV, source)."""
    cands = _roster(fav, other)
    egp = _FixedProvider({p.player_id: 0.6 for p in cands})
    settings = TopscorersSettings(enforce_team_diversification=False)
    with structlog.testing.capture_logs() as logs:
        rank_candidates(Phase.GROUP, cands, real_rules, e_goals_provider=egp, settings=settings)
    spot = [e for e in logs if e["event"] == "topscorer_spot_check"]
    assert len(spot) == 1
    ranking = spot[0]["ranking"]
    assert ranking  # non-empty top-N table
    row = ranking[0]
    # the sanity-check fields a human needs (R8)
    for key in ("player", "pos", "e_goals", "ev", "source", "selectable"):
        assert key in row


def test_live_misjoin_end_to_end_gk_not_top_slate(real_rules, fav, other) -> None:
    """End-to-end: real market odds with a colliding outfield 'Garcia' line + a 'Joan Garcia' GK.

    Before the fix the keeper mis-joined Aleix Garcia's line and topped the slate (E[goals]>0 x 32).
    Now the matcher refuses the GK fuzzy-join (-> GK prior 0.0) AND GK is excluded -> never picked.
    """
    keeper = player("gk", "Joan Garcia", fav, Position.GK)  # GK, shares surname with the book line
    strikers = [player(f"a{i}", f"Striker {i}", other, Position.ATT) for i in range(6)]
    # the book lists the OUTFIELD Aleix Garcia (not the keeper) plus the strikers' YES prices
    book = {"Aleix Garcia": 9.0, **{f"Striker {i}": 2.5 for i in range(6)}}
    snap = scorer_snapshot("ESP-x", book)
    egp = MarketEGoalsProvider(
        snapshots_by_team={fav.iso3: [snap], other.iso3: [snap]}, group_match_count=3
    )
    settings = TopscorersSettings(enforce_team_diversification=False)
    rows = rank_candidates(
        Phase.GROUP, [keeper, *strikers], real_rules, e_goals_provider=egp, settings=settings
    )
    gk_row = next(r for r in rows if r.player.player_id == "gk")
    assert gk_row.backend == "fbref_xg"  # did NOT mis-join the market line; fell back
    assert gk_row.expected_goals == 0.0  # position-aware GK prior
    assert gk_row.excluded is True
    picks = pick_topscorers(
        Phase.GROUP, [keeper, *strikers], real_rules, e_goals_provider=egp, settings=settings
    )
    assert all(p.player.position is not Position.GK for p in picks)
    assert "gk" not in {p.player.player_id for p in picks}


def test_team_diversification_caps_picks_per_team(real_rules, fav, other) -> None:
    # Three well-stocked teams so the cap binds without backfill (count=4, cap=2, >=2 teams needed).
    third = team("ARG", "Argentina")
    cands = [
        *_roster(fav, other),
        player("c1", "Striker C1", third, Position.ATT),
        player("c2", "Striker C2", third, Position.ATT),
        player("c3", "Striker C3", third, Position.ATT),
    ]
    egp = _FixedProvider({p.player_id: 0.6 for p in cands})
    settings = TopscorersSettings(max_candidates_per_team=2, enforce_team_diversification=True)
    picks = pick_topscorers(Phase.R32, cands, real_rules, e_goals_provider=egp, settings=settings)
    per_team: dict[str, int] = {}
    for p in picks:
        per_team[p.player.team.iso3] = per_team.get(p.player.team.iso3, 0) + 1
    assert sum(per_team.values()) == 4  # R32 count
    # cap genuinely binds: no team exceeds 2 (enough diversity to avoid backfill)
    assert max(per_team.values()) <= 2
    assert len(per_team) >= 2  # spread across teams, not all from one

    # and the backfill path: too few teams to honor the cap -> still returns `count`
    egp2 = _FixedProvider({p.player_id: 0.6 for p in _roster(fav, other)})
    picks2 = pick_topscorers(
        Phase.GROUP, _roster(fav, other), real_rules,
        e_goals_provider=egp2,
        settings=TopscorersSettings(max_candidates_per_team=2, enforce_team_diversification=True),
    )
    assert len(picks2) == 6  # backfilled past the cap to honor count


def test_fallback_prior_path_without_odds(real_rules, fav) -> None:
    """AC#5: no odds anywhere -> provider falls back to priors, picks still finite."""
    striker = player("st", "Star Striker", fav, Position.ATT)
    pen_def = player("pd", "Penalty Defender", fav, Position.DEF, pen=True)
    egp = MarketEGoalsProvider(
        snapshots_by_team=None,
        group_match_count=3,
        priors={"st": 0.3, "pd": 0.2},  # E[goals/match]
    )
    picks = pick_topscorers(
        Phase.GROUP, [striker, pen_def], real_rules,
        e_goals_provider=egp, settings=TopscorersSettings(enforce_team_diversification=False),
    )
    assert len(picks) == 2
    assert all(math.isfinite(p.expected_goals) and p.expected_goals > 0 for p in picks)
    # pen_def: E[goals]=0.2*3=0.6, EV=0.6*32=19.2 ; striker: 0.3*3=0.9, EV=0.9*8=7.2
    assert picks[0].player.player_id == "pd"


def test_market_primary_then_fallback_backend(real_rules, fav) -> None:
    """AC#5: with odds -> market backend; without -> fallback; both finite (via ranking table)."""
    striker = player("st", "Star Striker", fav, Position.ATT)
    snap = scorer_snapshot("M", {"Star Striker": 1.8})
    egp_market = MarketEGoalsProvider(
        snapshots_by_team={fav.iso3: [snap]}, group_match_count=3
    )
    rows = rank_candidates(Phase.GROUP, [striker], real_rules, e_goals_provider=egp_market)
    assert rows[0].backend == "market"
    assert rows[0].expected_goals > 0.0

    egp_fb = MarketEGoalsProvider(group_match_count=3, priors={"st": 0.25})
    rows_fb = rank_candidates(Phase.GROUP, [striker], real_rules, e_goals_provider=egp_fb)
    assert rows_fb[0].backend == "fbref_xg"
    assert math.isclose(rows_fb[0].expected_goals, 0.25 * 3)


def test_provider_threads_team_xg_context(real_rules, fav, other) -> None:
    """MarketEGoalsProvider applies the per-team TeamXGContext: easy-opener team deflated vs no-ctx.

    The fav's striker is matched in only his ONE booked (easy) match (team xG 3.0 of a 5.0 group
    total), so his E[goals] is scaled by 5/3 instead of being averaged-and-x3 -> a LOWER E[goals]
    than the no-context (legacy avg*3) provider.
    """
    striker_fav = player("sf", "Star Striker", fav, Position.ATT)
    snap = scorer_snapshot("M", {"Star Striker": 2.0})
    legacy = MarketEGoalsProvider(snapshots_by_team={fav.iso3: [snap]}, group_match_count=3)
    fixed = MarketEGoalsProvider(
        snapshots_by_team={fav.iso3: [snap]},
        group_match_count=3,
        team_xg_by_iso3={
            fav.iso3: TeamXGContext(xg_by_snapshot_index=(3.0,), xg_total=5.0)
        },
    )
    legacy_e = legacy.estimate(striker_fav, Phase.GROUP).expected_goals
    fixed_e = fixed.estimate(striker_fav, Phase.GROUP).expected_goals
    assert fixed_e < legacy_e  # easy-opener team deflated by the share-of-full-group scaling
    # legacy = lam*3 (avg of 1 matched rate *3); fixed = lam*(5/3)
    assert math.isclose(fixed_e, legacy_e * (5.0 / 3.0) / 3.0, rel_tol=1e-12)


def test_per_phase_reselection_is_stateless(real_rules, fav, other) -> None:
    """AC#7: selecting a KO slate doesn't touch group state; counts come from that phase's rules."""
    cands = _roster(fav, other)
    egp = _FixedProvider({p.player_id: 0.6 for p in cands})
    settings = TopscorersSettings(enforce_team_diversification=False)
    group = pick_topscorers(Phase.GROUP, cands, real_rules, e_goals_provider=egp, settings=settings)
    ko = pick_topscorers(Phase.R16, cands, real_rules, e_goals_provider=egp, settings=settings)
    again = pick_topscorers(Phase.GROUP, cands, real_rules, e_goals_provider=egp, settings=settings)
    assert len(group) == 6 and len(ko) == 4
    assert [p.player.player_id for p in group] == [p.player.player_id for p in again]


def test_provisional_gate_strict_raises_on_rule(rules_provisional_count, fav, other) -> None:
    """AC#8: strict + provisional count -> ProvisionalRuleError; lenient -> proceed."""
    cands = _roster(fav, other)
    egp = _FixedProvider({p.player_id: 0.6 for p in cands})
    with pytest.raises(ProvisionalRuleError):
        pick_topscorers(
            Phase.GROUP, cands, rules_provisional_count,
            e_goals_provider=egp, settings=TopscorersSettings(strict_provisional=True),
        )
    # lenient: warns and proceeds
    picks = pick_topscorers(
        Phase.GROUP, cands, rules_provisional_count,
        e_goals_provider=egp,
        settings=TopscorersSettings(strict_provisional=False, enforce_team_diversification=False),
    )
    assert len(picks) == 6


def test_provisional_gate_strict_raises_on_position_source(real_rules, fav) -> None:
    """AC#8 / R8: strict + provisional position_source -> PositionUnverifiedError."""
    p = player("p", "Unverified Def", fav, Position.DEF, position_source="provisional", pen=True)
    egp = _FixedProvider({"p": 0.5})
    with pytest.raises(PositionUnverifiedError):
        pick_topscorers(
            Phase.GROUP, [p], real_rules,
            e_goals_provider=egp, settings=TopscorersSettings(strict_provisional=True),
        )


def test_no_candidates_raises(real_rules) -> None:
    egp = _FixedProvider({})
    with pytest.raises(NoCandidatesError):
        pick_topscorers(Phase.GROUP, [], real_rules, e_goals_provider=egp)


def test_all_below_floor_raises(real_rules, fav) -> None:
    p = player("p", "Non Scorer", fav, Position.DEF, pen=True)
    egp = _FixedProvider({"p": 0.01})  # below default floor 0.15
    with pytest.raises(NoCandidatesError):
        pick_topscorers(
            Phase.GROUP, [p], real_rules,
            e_goals_provider=egp, settings=TopscorersSettings(min_expected_goals_phase=0.15),
        )


def test_spot_check_positions_for_flagged_takers(fav, other) -> None:
    """AC#3 (R8): assert Position for the flagged penalty/set-piece takers (the slate-swinging picks)."""
    cands = _roster(fav, other)
    by_id = {p.player_id: p for p in cands}
    assert by_id["d1"].position is Position.DEF and by_id["d1"].is_penalty_taker
    assert by_id["m1"].position is Position.MID and by_id["m1"].is_set_piece_taker
    assert by_id["a1"].position is Position.ATT


def test_topscorer_service_satisfies_protocol_and_matches_function(real_rules, fav, other) -> None:
    """Fix #3: a concrete object satisfies TopscorerSelector and matches the function output."""
    cands = _roster(fav, other)
    egp = _FixedProvider({p.player_id: 0.6 for p in cands})
    settings = TopscorersSettings(enforce_team_diversification=False)
    svc = TopscorerService(settings=settings)
    # runtime_checkable Protocol satisfaction (the bug: function impl satisfied no object)
    assert isinstance(svc, TopscorerSelector)
    obj_picks = svc.pick_topscorers(Phase.GROUP, cands, real_rules, e_goals_provider=egp)
    fn_picks = pick_topscorers(
        Phase.GROUP, cands, real_rules, e_goals_provider=egp, settings=settings
    )
    assert len(obj_picks) == 6
    assert [p.player.player_id for p in obj_picks] == [p.player.player_id for p in fn_picks]
    # the wrapper also exposes ranking + edge report objects for WP6
    assert svc.rank_candidates(Phase.GROUP, cands, real_rules, e_goals_provider=egp)
    assert svc.contrarian_value_report(
        Phase.GROUP, cands, real_rules, e_goals_provider=egp
    ).phase is Phase.GROUP
