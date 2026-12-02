"""Tests for sanity.py — the 3-section panel and the component-budget invariant."""

from __future__ import annotations

import pytest
from scorito_contracts import Phase
from scorito_strategy import (
    assemble_entry,
    component_budget,
    render_sanity_panel,
)


def _entry(draw, scorelines, topscorers, champion, rules, standings_ev=0.0):
    return assemble_entry(
        Phase.GROUP,
        scorelines,
        topscorers,
        champion,
        rules,
        fixtures=draw,
        standings_ev=standings_ev,
    )


def test_component_budget_sums_to_entry_total(draw, scorelines, topscorers, champion, rules):
    standings_ev = 555.0
    entry = _entry(draw, scorelines, topscorers, champion, rules, standings_ev=standings_ev)
    budget = component_budget(entry, standings_ev=standings_ev)
    assert budget["total"] == pytest.approx(entry.expected_total_points)
    assert budget["match"] + budget["standings"] + budget["topscorer"] + budget["champion"] == pytest.approx(
        budget["total"]
    )


def test_panel_has_three_sections(draw, scorelines, topscorers, champion, rules, grids):
    entry = _entry(draw, scorelines, topscorers, champion, rules, standings_ev=300.0)
    panel = render_sanity_panel(entry, grids, standings_ev=300.0)
    assert "COMPONENT POINT BUDGET" in panel
    assert "TOP ALTERNATIVES PER MATCH" in panel
    assert "WHERE WE DIFFER FROM CHALK" in panel
    assert panel.strip()  # non-empty


def test_panel_budget_text_sums(draw, scorelines, topscorers, champion, rules):
    standings_ev = 100.0
    entry = _entry(draw, scorelines, topscorers, champion, rules, standings_ev=standings_ev)
    panel = render_sanity_panel(entry, None, standings_ev=standings_ev)
    # The "no grids" branch is exercised and reported, not silently empty.
    assert "no grids supplied" in panel
    assert f"{entry.expected_total_points:.2f}" in panel


def test_panel_flags_differences_from_chalk(draw, scorelines, topscorers, champion, rules, grids):
    entry = _entry(draw, scorelines, topscorers, champion, rules)
    panel = render_sanity_panel(entry, grids)
    # Our synthetic picks deviate from the constructed modal cells for several matches.
    assert "vs chalk" in panel
