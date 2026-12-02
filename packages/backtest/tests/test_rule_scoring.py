"""Rule-scoring tests: a hand-computed Scorito total on a toy tournament under the VERIFIED rules,
component sum, standings derivation, and the graceful-omission of missing components."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from scorito_backtest import rule_scoring
from scorito_backtest.errors import ResultJoinError
from scorito_backtest.rule_scoring import RealizedResults
from scorito_contracts import (
    ChampionPick,
    Entry,
    Phase,
    Player,
    Position,
    ScorelinePick,
    TopscorerPick,
)

from .conftest import team, toy_group_entry


def test_scorelines_hand_computed(verified_rules):
    # GROUP verified: exact=45, toto=30, NON-stacking (take the higher).
    # m1 pick 2-1 vs actual 2-1 -> exact -> 45
    # m2 pick 1-0 vs actual 3-1 -> home win both, not exact -> toto -> 30
    # m3 pick 0-0 vs actual 1-0 -> wrong result (draw vs home win) -> 0
    entry = toy_group_entry([("m1", 2, 1), ("m2", 1, 0), ("m3", 0, 0)])
    results = RealizedResults(
        dataset="TOY",
        scorelines={"m1": (2, 1), "m2": (3, 1), "m3": (1, 0)},
    )
    out = rule_scoring.score_entry(entry, results, verified_rules)
    assert out.per_component["scorelines"] == pytest.approx(75.0)
    assert out.total_points == pytest.approx(75.0)
    assert out.dataset == "TOY"
    assert out.scoring_rules_digest  # non-empty


def test_missing_result_raises(verified_rules):
    entry = toy_group_entry([("m1", 1, 0)])
    results = RealizedResults(dataset="TOY", scorelines={})  # m1 absent
    with pytest.raises(ResultJoinError):
        rule_scoring.score_entry(entry, results, verified_rules)


def test_components_sum_to_total(verified_rules):
    # scorelines + champion + topscorers all present; per_component must sum to total.
    nld = team("NLD")
    striker = Player(
        player_id="p1", display="Striker", team=nld, position=Position.ATT
    )
    entry = Entry(
        created_utc=datetime(2026, 6, 11, tzinfo=UTC),
        phase=Phase.GROUP,
        scorelines=(ScorelinePick(match_id="m1", home_goals=2, away_goals=1, expected_points=0.0),),
        topscorers=(
            TopscorerPick(phase=Phase.GROUP, player=striker, expected_goals=2.0, expected_points=0.0),
        ),
        champion=ChampionPick(team=nld, p_champion=0.2, expected_points=0.0),
    )
    results = RealizedResults(
        dataset="TOY",
        scorelines={"m1": (2, 1)},  # exact -> 45
        player_goals={"p1": 2},  # GROUP ATT per_goal=8 -> 16
        champion_iso3="NLD",  # champion_bonus 250
    )
    out = rule_scoring.score_entry(entry, results, verified_rules)
    assert out.per_component["scorelines"] == pytest.approx(45.0)
    assert out.per_component["topscorers"] == pytest.approx(16.0)
    assert out.per_component["champion"] == pytest.approx(250.0)
    assert out.total_points == pytest.approx(sum(out.per_component.values()))
    assert out.total_points == pytest.approx(311.0)


def test_champion_wrong_pick_scores_zero(verified_rules):
    entry = Entry(
        created_utc=datetime(2026, 6, 11, tzinfo=UTC),
        phase=Phase.GROUP,
        scorelines=(ScorelinePick(match_id="m1", home_goals=1, away_goals=0, expected_points=0.0),),
        topscorers=(),
        champion=ChampionPick(team=team("BRA"), p_champion=0.2, expected_points=0.0),
    )
    results = RealizedResults(dataset="TOY", scorelines={"m1": (1, 0)}, champion_iso3="ARG")
    out = rule_scoring.score_entry(entry, results, verified_rules)
    assert out.per_component["champion"] == 0.0


def test_missing_topscorer_goals_omits_component(verified_rules):
    entry = toy_group_entry([("m1", 1, 0)])
    results = RealizedResults(dataset="TOY", scorelines={"m1": (1, 0)})  # no player_goals
    out = rule_scoring.score_entry(entry, results, verified_rules)
    assert "topscorers" not in out.per_component  # omitted, not zeroed
    assert "standings" not in out.per_component


def test_standings_derived_from_picks(verified_rules):
    # A 4-team group, 6 round-robin matches. We predict the table PERFECTLY -> 4 correct positions ->
    # 4 * 25 = 100 points (the cap). Teams A,B,C,D; results make A>B>C>D unambiguously.
    teams = ["A", "B", "C", "D"]
    # round-robin orientation (home, away) -> realized score
    realized = {
        ("A", "B"): (2, 0),
        ("A", "C"): (2, 0),
        ("A", "D"): (2, 0),
        ("B", "C"): (1, 0),
        ("B", "D"): (1, 0),
        ("C", "D"): (1, 0),
    }
    # A wins all (9), B wins 2 (6), C wins 1 (3), D loses all (0). Clean order A>B>C>D.
    match_ids = {
        ("A", "B"): "g1",
        ("A", "C"): "g2",
        ("A", "D"): "g3",
        ("B", "C"): "g4",
        ("B", "D"): "g5",
        ("C", "D"): "g6",
    }
    orientation = {"GRP": {mid: ho for ho, mid in match_ids.items()}}
    # Predict every match exactly as realized -> predicted table == realized table.
    picks = [(match_ids[ho], realized[ho][0], realized[ho][1]) for ho in realized]
    entry = toy_group_entry(picks)
    results = RealizedResults(
        dataset="TOY",
        scorelines={match_ids[ho]: realized[ho] for ho in realized},
        groups={"GRP": teams},
        group_matches={"GRP": realized},
    )
    out = rule_scoring.score_entry(
        entry, results, verified_rules, group_orientation=orientation
    )
    assert out.per_component["standings"] == pytest.approx(100.0)


def test_standings_wrong_table_scores_less(verified_rules):
    teams = ["A", "B", "C", "D"]
    realized = {
        ("A", "B"): (2, 0),
        ("A", "C"): (2, 0),
        ("A", "D"): (2, 0),
        ("B", "C"): (1, 0),
        ("B", "D"): (1, 0),
        ("C", "D"): (1, 0),
    }
    match_ids = {ho: f"g{i}" for i, ho in enumerate(realized, 1)}
    orientation = {"GRP": {mid: ho for ho, mid in match_ids.items()}}
    # Predict the EXACT OPPOSITE outcomes -> a flipped table -> 0 correct positions (D>C>B>A).
    flipped = {ho: (s[1], s[0]) for ho, s in realized.items()}
    picks = [(match_ids[ho], flipped[ho][0], flipped[ho][1]) for ho in realized]
    entry = toy_group_entry(picks)
    results = RealizedResults(
        dataset="TOY",
        scorelines={match_ids[ho]: realized[ho] for ho in realized},
        groups={"GRP": teams},
        group_matches={"GRP": realized},
    )
    out = rule_scoring.score_entry(
        entry, results, verified_rules, group_orientation=orientation
    )
    assert out.per_component["standings"] < 100.0


def test_rank_group_tiebreaker_h2h(verified_rules):
    # Two teams level on points; head-to-head decides. A beat B -> A ranks above B.
    teams = ["A", "B", "C", "D"]
    outcome = {
        ("A", "B"): (1, 0),  # A beats B (h2h)
        ("A", "C"): (0, 1),
        ("A", "D"): (1, 0),
        ("B", "C"): (1, 0),
        ("B", "D"): (1, 0),
        ("C", "D"): (0, 1),
    }
    # A: W vs B, L vs C, W vs D = 6; B: L vs A, W vs C, W vs D = 6; level on 6. H2H: A beat B.
    order = rule_scoring.rank_group(teams, outcome, verified_rules.standings_tiebreakers)
    assert order.index("A") < order.index("B")
