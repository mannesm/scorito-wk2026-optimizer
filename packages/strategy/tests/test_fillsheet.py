"""Tests for fillsheet.py — the headline correctness gate (parse-back equality + checksum)."""

from __future__ import annotations

import pytest
from scorito_contracts import Phase
from scorito_strategy import (
    FillSheetError,
    assemble_entry,
    parse_fill_sheet,
    render_fill_sheet,
)


def _entry(draw, scorelines, topscorers, champion, rules):
    return assemble_entry(
        Phase.GROUP,
        scorelines,
        topscorers,
        champion,
        rules,
        fixtures=draw,
        standings_ev=0.0,
    )


def test_fillsheet_lists_all_72_in_group_order(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules)
    sheet = render_fill_sheet(entry, draw)
    parsed = parse_fill_sheet(sheet)
    assert parsed.n_scorelines == 72
    assert len(parsed.scorelines) == 72
    # Group labels appear A..L, in order.
    group_positions = [sheet.find(f"Group {g}") for g in "ABCDEFGHIJKL"]
    assert all(p != -1 for p in group_positions)
    assert group_positions == sorted(group_positions)


def test_fillsheet_roundtrips_scorelines_exactly(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules)
    sheet = render_fill_sheet(entry, draw)
    parsed = parse_fill_sheet(sheet)

    rendered = {(s.match_id, s.home_goals, s.away_goals) for s in entry.scorelines}
    got = set(parsed.scorelines)
    assert got == rendered  # zero drift, all present, no duplicates
    assert len(parsed.scorelines) == len(set(m for m, _, _ in parsed.scorelines))


def test_fillsheet_topscorers_and_champion(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules)
    parsed = parse_fill_sheet(render_fill_sheet(entry, draw))
    assert parsed.topscorers == tuple(t.player.player_id for t in entry.topscorers)
    assert len(parsed.topscorers) == rules.topscorer_count(Phase.GROUP)
    assert entry.champion is not None
    assert parsed.champion == entry.champion.team.iso3


def test_fillsheet_checksum_matches(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules)
    sheet = render_fill_sheet(entry, draw)
    total_goals = sum(s.home_goals + s.away_goals for s in entry.scorelines)
    assert f"72 scorelines, {total_goals} total goals" in sheet
    parsed = parse_fill_sheet(sheet)  # would raise on mismatch
    assert parsed.total_goals == total_goals


def test_fillsheet_tampered_checksum_raises(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules)
    sheet = render_fill_sheet(entry, draw)
    total_goals = sum(s.home_goals + s.away_goals for s in entry.scorelines)
    tampered = sheet.replace(
        f"72 scorelines, {total_goals} total goals",
        f"72 scorelines, {total_goals + 1} total goals",
    )
    with pytest.raises(FillSheetError, match="checksum mismatch"):
        parse_fill_sheet(tampered)


def test_fillsheet_deterministic(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules)
    assert render_fill_sheet(entry, draw) == render_fill_sheet(entry, draw)
