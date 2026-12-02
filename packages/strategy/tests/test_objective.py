"""Tests for objective.py — the swappable, rule-agnostic objective selector."""

from __future__ import annotations

import pytest
from scorito_contracts import Phase
from scorito_strategy import (
    Objective,
    ObjectiveContext,
    UnknownObjectiveError,
    assemble_entry,
    available_objectives,
    get_objective,
)


def _entry(draw, scorelines, topscorers, champion, rules, objective="ev_points"):
    return assemble_entry(
        Phase.GROUP,
        scorelines,
        topscorers,
        champion,
        rules,
        objective=objective,
        fixtures=draw,
        standings_ev=300.0,
    )


def test_registry_resolves_known_objectives():
    for name in ("ev_points", "expected_rank", "p_win"):
        obj = get_objective(name)
        assert isinstance(obj, Objective)
        assert obj.name == name
    assert available_objectives() == ("ev_points", "expected_rank", "p_win")


def test_unknown_objective_raises():
    with pytest.raises(UnknownObjectiveError, match="Unknown objective"):
        get_objective("does_not_exist")


def test_ev_points_score_equals_entry_total(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules)
    ctx = ObjectiveContext(rules=rules, standings_ev=300.0)
    assert get_objective("ev_points").score(entry, ctx) == pytest.approx(entry.expected_total_points)
    assert get_objective("ev_points").p_win_estimate(entry, ctx) is None


def test_expected_rank_equals_ev_points_first_order(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules, objective="expected_rank")
    ctx = ObjectiveContext(rules=rules, standings_ev=300.0)
    ev = get_objective("ev_points").score(entry, ctx)
    er = get_objective("expected_rank").score(entry, ctx)
    assert er == pytest.approx(ev)


def test_expected_rank_leverage_without_field_sim_is_inert(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules, objective="expected_rank")
    ctx_plain = ObjectiveContext(rules=rules, standings_ev=300.0, leverage=0.0)
    ctx_lev = ObjectiveContext(rules=rules, standings_ev=300.0, leverage=0.8)
    obj = get_objective("expected_rank")
    # No field model -> leverage cannot change the score (documented inert hook).
    assert obj.score(entry, ctx_lev) == pytest.approx(obj.score(entry, ctx_plain))


def test_p_win_stub_falls_back_without_field_sim(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules, objective="p_win")
    ctx = ObjectiveContext(rules=rules, standings_ev=300.0)
    obj = get_objective("p_win")
    assert obj.p_win_estimate(entry, ctx) is None
    assert obj.score(entry, ctx) == pytest.approx(entry.expected_total_points)


def test_p_win_uses_supplied_field_sim(draw, scorelines, topscorers, champion, rules):
    class FakeFieldSim:
        p_win = 0.0123
        expected_rank = 4200.0

    entry = _entry(draw, scorelines, topscorers, champion, rules, objective="p_win")
    ctx = ObjectiveContext(rules=rules, standings_ev=300.0, field_sim=FakeFieldSim())
    obj = get_objective("p_win")
    assert obj.p_win_estimate(entry, ctx) == pytest.approx(0.0123)
    assert obj.score(entry, ctx) == pytest.approx(0.0123)


def test_objective_swap_keeps_schema(draw, scorelines, topscorers, champion, rules):
    e_ev = _entry(draw, scorelines, topscorers, champion, rules, objective="ev_points")
    e_er = _entry(draw, scorelines, topscorers, champion, rules, objective="expected_rank")
    # Same structural shape; only the objective string differs.
    assert e_ev.objective == "ev_points"
    assert e_er.objective == "expected_rank"
    assert len(e_ev.scorelines) == len(e_er.scorelines) == 72
    assert len(e_ev.topscorers) == len(e_er.topscorers)
    assert e_ev.champion == e_er.champion
