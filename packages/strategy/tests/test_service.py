"""Tests for service.py — StrategyService.build_entry orchestration + the verified-rules path."""

from __future__ import annotations

import pytest
from scorito_contracts import Phase
from scorito_strategy import (
    StrategyOutputs,
    StrategyService,
    StrategySettings,
    parse_fill_sheet,
)


def _svc(**kw) -> StrategyService:
    return StrategyService(StrategySettings(strict_rules=kw.pop("strict_rules", False), **kw))


def test_build_entry_ev_points(draw, scorelines, topscorers, champion, rules):
    out = _svc(objective="ev_points").build_entry(
        Phase.GROUP,
        scorelines,
        topscorers,
        champion,
        rules,
        fixtures=draw,
        standings_ev=300.0,
    )
    assert isinstance(out, StrategyOutputs)
    assert out.entry.objective == "ev_points"
    assert out.entry.p_win_estimate is None
    assert out.objective_score == pytest.approx(out.entry.expected_total_points)
    assert parse_fill_sheet(out.fill_sheet).n_scorelines == 72
    assert "COMPONENT POINT BUDGET" in out.sanity_panel


def test_build_entry_expected_rank_default(draw, scorelines, topscorers, champion, rules):
    out = _svc(objective="expected_rank").build_entry(
        Phase.GROUP, scorelines, topscorers, champion, rules, fixtures=draw, standings_ev=300.0
    )
    assert out.entry.objective == "expected_rank"
    assert out.entry.p_win_estimate is None  # no field sim supplied
    assert out.objective_score == pytest.approx(out.entry.expected_total_points)


def test_build_entry_p_win_with_field_sim_stamps_estimate(draw, scorelines, topscorers, champion, rules):
    class FakeFieldSim:
        p_win = 0.004

    out = _svc(objective="p_win").build_entry(
        Phase.GROUP,
        scorelines,
        topscorers,
        champion,
        rules,
        fixtures=draw,
        standings_ev=300.0,
        field_sim=FakeFieldSim(),
    )
    assert out.entry.objective == "p_win"
    assert out.entry.p_win_estimate == pytest.approx(0.004)
    # entry_hash is re-stamped over the final entry (with p_win) and stays consistent.
    from scorito_strategy import compute_entry_hash

    assert compute_entry_hash(out.entry) == out.entry.entry_hash


def test_build_entry_verified_rules_strict(draw, scorelines, topscorers, champion, verified_rules):
    # The shipped verified YAML must pass the strict gate and produce a valid entry.
    svc = StrategyService(StrategySettings(strict_rules=True, objective="ev_points"))
    expected_ts = verified_rules.topscorer_count(Phase.GROUP)
    from tests.conftest import build_topscorers

    out = svc.build_entry(
        Phase.GROUP,
        scorelines,
        build_topscorers(expected_ts),
        champion,
        verified_rules,
        fixtures=draw,
        standings_ev=1200.0,
    )
    assert out.entry.objective == "ev_points"
    assert len(out.entry.topscorers) == expected_ts


def test_build_entry_unknown_objective_raises(draw, scorelines, topscorers, champion, rules):
    from scorito_strategy import UnknownObjectiveError

    with pytest.raises(UnknownObjectiveError):
        _svc(objective="ev_points").build_entry(
            Phase.GROUP,
            scorelines,
            topscorers,
            champion,
            rules,
            fixtures=draw,
            objective="bogus",
        )


def test_manual_adapter_from_service(draw):
    adapter = StrategyService().manual_adapter(draw)
    assert adapter.name == "manual_fill_sheet"
