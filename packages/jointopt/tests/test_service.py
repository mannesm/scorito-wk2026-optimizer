"""JointOptService end-to-end: EV mode, p_win mode with a field, refusal, gate, leverage clamp."""

from __future__ import annotations

import pytest
from scorito_contracts import Confidence
from scorito_contracts.scoring import MatchPhasePoints, RuleValue
from scorito_jointopt import (
    FieldRequiredError,
    FieldSimReport,
    FocalInflationField,
    JointOptService,
    JointOptSettings,
    PrizeTable,
)
from scorito_jointopt.errors import ProvisionalRulesError


def _settings(**over: object) -> JointOptSettings:
    base = JointOptSettings(
        objective="ev", n_opponents=40, candidate_k=3, local_search_iters=8, seed=0, crn=True
    )
    return base.model_copy(update=dict(over))


def test_run_ev_mode_no_field(ev_entry, universes, rules, draw, grids, team_shares) -> None:
    svc = JointOptService(_settings(objective="ev"))
    best, report = svc.run(
        ev_entry, universes=universes, rules=rules, draw=draw, grids=grids, team_shares=team_shares
    )
    assert isinstance(report, FieldSimReport)
    assert report.objective == "ev"
    assert report.n_opponents == 0
    assert "ev" in report.mc_se
    assert len(best.scorelines) == 72


def test_run_pwin_with_field(
    ev_entry, universes, rules, draw, grids, team_shares, champion_probs, topscorer_e_goals
) -> None:
    svc = JointOptService(
        _settings(
            objective="p_win",
            optimize_scorelines=False,
            optimize_topscorers=False,
            pool_profile="subleague",
        )
    )
    field = FocalInflationField(rules)
    best, report = svc.run(
        ev_entry,
        universes=universes,
        rules=rules,
        draw=draw,
        grids=grids,
        team_shares=team_shares,
        field_model=field,
        champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals,
    )
    assert 0.0 <= report.p_win <= 1.0
    assert report.n_opponents == 40
    assert report.expected_rank >= 1.0
    assert "p_win" in report.mc_se
    assert report.disclaimer  # R6 disclaimer present
    assert any("flipped" in note for note in report.leverage_notes)


def test_run_eprize_with_field(
    ev_entry, universes, rules, draw, grids, team_shares, champion_probs, topscorer_e_goals
) -> None:
    svc = JointOptService(
        _settings(
            objective="e_prize",
            optimize_scorelines=False,
            optimize_topscorers=False,
            pool_profile="subleague",
        )
    )
    field = FocalInflationField(rules)
    table = PrizeTable(tiers=((1, 1000.0), (10, 100.0), (100, 10.0)), payout_outside=0.0)
    best, report = svc.run(
        ev_entry,
        universes=universes,
        rules=rules,
        draw=draw,
        grids=grids,
        team_shares=team_shares,
        field_model=field,
        champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals,
        prize_table=table,
    )
    assert report.expected_prize >= 0.0
    assert "expected_prize" in report.mc_se


def test_pwin_without_field_refuses(ev_entry, universes, rules, draw, grids, team_shares) -> None:
    """objective='p_win' with no field_model must RAISE FieldRequiredError (never silent EV fallback)."""
    svc = JointOptService(_settings(objective="p_win"))
    with pytest.raises(FieldRequiredError):
        svc.run(ev_entry, universes=universes, rules=rules, draw=draw, grids=grids, team_shares=team_shares)


def test_provisional_rule_in_loop_raises(ev_entry, universes, draw, grids, team_shares) -> None:
    """A provisional scoring value the scorer depends on raises ProvisionalRulesError under strict mode."""
    from scorito_contracts import Phase as P
    from scorito_contracts import Position

    # Build rules with a PROVISIONAL champion_bonus (a field the scorer uses).
    per_goal = {P.GROUP: {pos: RuleValue(value=8.0, source=Confidence.VERIFIED) for pos in Position}}
    rules = __import__("scorito_contracts").ScoringRules(
        match={P.GROUP: MatchPhasePoints(
            exact=RuleValue(value=45.0, source=Confidence.VERIFIED),
            toto=RuleValue(value=30.0, source=Confidence.VERIFIED),
        )},
        exact_and_toto_stack=RuleValue(value=0.0, source=Confidence.VERIFIED),
        standings_per_position=RuleValue(value=25.0, source=Confidence.VERIFIED),
        standings_max_per_group=100,
        standings_tiebreakers=(
            "h2h_points", "h2h_goal_difference", "h2h_goals_scored",
            "reapply_h2h_among_still_tied", "overall_goal_difference",
            "overall_goals_scored", "fifa_ranking",
        ),
        topscorer_counts={P.GROUP: RuleValue(value=6.0, source=Confidence.VERIFIED)},
        topscorer_per_goal=per_goal,
        scoring_goals_only=RuleValue(value=1.0, source=Confidence.VERIFIED),
        champion_bonus=RuleValue(value=250.0, source=Confidence.PROVISIONAL),  # the provisional field
    )
    svc = JointOptService(_settings(objective="ev", strict_rules=True))
    with pytest.raises(ProvisionalRulesError):
        svc.run(ev_entry, universes=universes, rules=rules, draw=draw, grids=grids, team_shares=team_shares)


@pytest.mark.slow
def test_leverage_clamp_limits_flips(
    ev_entry, universes, rules, draw, grids, team_shares, champion_probs, topscorer_e_goals
) -> None:
    """The national clamp permits FEWER flips than the subleague clamp (directional monotonicity check)."""
    field = FocalInflationField(rules)

    def flips_for(profile: str) -> int:
        svc = JointOptService(
            _settings(objective="p_win", pool_profile=profile, optimize_topscorers=False)
        )
        _best, report = svc.run(
            ev_entry, universes=universes, rules=rules, draw=draw, grids=grids,
            team_shares=team_shares, field_model=field, champion_probs=champion_probs,
            topscorer_e_goals=topscorer_e_goals,
        )
        note = next(n for n in report.leverage_notes if "flipped off the EV warm start" in n)
        return int(note.split(":")[-1])

    national = flips_for("national")
    subleague = flips_for("subleague")
    # Subleague allows at least as many flips as national (looser clamp); national is bounded below it.
    assert subleague >= national
