"""Tests for submit.py — the SubmissionAdapter Protocol + ManualFillSheetAdapter (ADR-0002)."""

from __future__ import annotations

import pytest
from scorito_contracts import Phase
from scorito_strategy import (
    ManualFillSheetAdapter,
    PlaywrightAdapter,
    SubmissionAdapter,
    assemble_entry,
    parse_fill_sheet,
)


def _entry(draw, scorelines, topscorers, champion, rules):
    return assemble_entry(
        Phase.GROUP, scorelines, topscorers, champion, rules, fixtures=draw, standings_ev=0.0
    )


def test_manual_adapter_satisfies_protocol(draw):
    adapter = ManualFillSheetAdapter(draw)
    assert isinstance(adapter, SubmissionAdapter)
    assert adapter.name == "manual_fill_sheet"


def test_manual_adapter_returns_fill_sheet_not_submitted(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules)
    result = ManualFillSheetAdapter(draw).submit(entry)
    assert result.method == "manual_fill_sheet"
    assert result.submitted is False
    # The artifact is the fill-sheet and parses back to the entry's picks.
    parsed = parse_fill_sheet(result.artifact)
    assert parsed.n_scorelines == 72
    assert entry.champion is not None
    assert parsed.champion == entry.champion.team.iso3


def test_playwright_adapter_is_documented_stub(draw, scorelines, topscorers, champion, rules):
    entry = _entry(draw, scorelines, topscorers, champion, rules)
    with pytest.raises(NotImplementedError):
        PlaywrightAdapter().submit(entry)
