"""WP0 acceptance: the verified objective loads, the gate works, scoring is correct."""

from __future__ import annotations

import pytest
from scorito_contracts import (
    KNOWN_RULE_PATHS,
    Confidence,
    Phase,
    Position,
    RuleNotVerifiedError,
    ScoringRules,
    UnknownRulePathError,
    get_settings,
)


@pytest.fixture(scope="module")
def rules() -> ScoringRules:
    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


def test_verified_match_points(rules: ScoringRules) -> None:
    assert rules.exact_points(Phase.GROUP) == 45
    assert rules.toto_points(Phase.GROUP) == 30
    assert rules.exact_points(Phase.FINAL) == 270
    assert rules.toto_points(Phase.FINAL) == 180


def test_match_points_linear_in_round_index(rules: ScoringRules) -> None:
    for phase in Phase:
        assert rules.exact_points(phase) == 45 * phase.round_index
        assert rules.toto_points(phase) == 30 * phase.round_index


def test_topscorer_multipliers_and_counts(rules: ScoringRules) -> None:
    assert rules.per_goal_points(Phase.GROUP, Position.DEF) == 32
    assert rules.per_goal_points(Phase.GROUP, Position.GK) == 32
    assert rules.per_goal_points(Phase.GROUP, Position.MID) == 16
    assert rules.per_goal_points(Phase.GROUP, Position.ATT) == 8
    assert rules.per_goal_points(Phase.FINAL, Position.DEF) == 192
    # 4:2:1 ratio every phase
    for phase in Phase:
        d = rules.per_goal_points(phase, Position.DEF)
        m = rules.per_goal_points(phase, Position.MID)
        a = rules.per_goal_points(phase, Position.ATT)
        assert (d, m, a) == (4 * a, 2 * a, a)
    assert rules.topscorer_count(Phase.GROUP) == 6
    assert rules.topscorer_count(Phase.R32) == 4


def test_standings_and_champion(rules: ScoringRules) -> None:
    assert rules.standings_per_position.value == 25
    assert rules.standings_max_per_group == 100
    assert rules.champion_bonus.value == 250
    assert rules.standings_tiebreakers[0] == "h2h_points"


def test_points_for_match_non_stacking(rules: ScoringRules) -> None:
    # exact and toto do NOT stack (verified): take the higher
    assert rules.exact_and_toto_stack.value == 0.0
    assert rules.points_for_match(Phase.GROUP, 2, 1, 2, 1) == 45  # exact
    assert rules.points_for_match(Phase.GROUP, 2, 1, 4, 2) == 30  # toto only
    assert rules.points_for_match(Phase.GROUP, 2, 1, 0, 1) == 0  # wrong
    assert rules.points_for_match(Phase.GROUP, 1, 1, 3, 3) == 30  # draw toto
    assert rules.points_for_match(Phase.FINAL, 1, 0, 1, 0) == 270


def test_provisional_gate_passes_on_verified(rules: ScoringRules) -> None:
    used = {
        "match.GROUP.exact",
        "match.GROUP.toto",
        "topscorers.GROUP.per_goal.DEF",
        "topscorers.GROUP.count",
        "standings.per_position",
        "champion_bonus",
    }
    assert rules.assert_verified(used, strict=True) == []


def test_provisional_gate_raises_when_provisional() -> None:
    rules = ScoringRules.from_yaml(get_settings().scoring_rules_path)
    # forge a provisional value and confirm the gate trips
    forged = rules.model_copy(
        update={
            "champion_bonus": rules.champion_bonus.model_copy(
                update={"source": Confidence.PROVISIONAL}
            )
        }
    )
    assert forged.assert_verified({"champion_bonus"}, strict=False) == ["champion_bonus"]
    with pytest.raises(RuleNotVerifiedError):
        forged.assert_verified({"champion_bonus"}, strict=True)


def test_known_rule_paths_and_resolver(rules: ScoringRules) -> None:
    assert "match.GROUP.exact" in KNOWN_RULE_PATHS
    assert "topscorers.FINAL.per_goal.GK" in KNOWN_RULE_PATHS
    assert rules.rule_value_at("champion_bonus").value == 250
    with pytest.raises(UnknownRulePathError):
        rules.rule_value_at("match.GROUP.bogus")
