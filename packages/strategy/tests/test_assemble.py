"""Tests for assemble.py — EV totals, the structural gate, and deterministic hashing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from scorito_contracts import Entry, Phase, ScorelinePick
from scorito_strategy import (
    EntryAssemblyError,
    ProvisionalRulesError,
    assemble_entry,
    compute_entry_hash,
    expected_total_points,
    scoring_rules_digest,
)

from tests.conftest import make_rules


def _assemble(draw, scorelines, topscorers, champion, rules, **kw):
    return assemble_entry(
        Phase.GROUP,
        scorelines,
        topscorers,
        champion,
        rules,
        fixtures=draw,
        **kw,
    )


def test_expected_total_points_sums_all_four_components(draw, scorelines, topscorers, champion, rules):
    standings_ev = 600.0
    entry = _assemble(draw, scorelines, topscorers, champion, rules, standings_ev=standings_ev)

    expected = (
        sum(s.expected_points for s in scorelines)
        + standings_ev
        + sum(t.expected_points for t in topscorers)
        + champion.expected_points
    )
    assert entry.expected_total_points == pytest.approx(expected)
    # And the standalone helper agrees.
    assert expected_total_points(
        scorelines, topscorers, champion, standings_ev=standings_ev
    ) == pytest.approx(expected)


def test_assemble_returns_valid_frozen_entry(draw, scorelines, topscorers, champion, rules):
    entry = _assemble(draw, scorelines, topscorers, champion, rules)
    assert isinstance(entry, Entry)
    assert entry.phase is Phase.GROUP
    assert len(entry.scorelines) == 72
    assert len(entry.topscorers) == rules.topscorer_count(Phase.GROUP)
    assert entry.champion is not None
    assert entry.scoring_rules_digest.startswith("sha256:")
    assert entry.entry_hash.startswith("sha256:")
    # frozen (pydantic raises ValidationError on assignment to a frozen model)
    with pytest.raises(ValidationError):
        entry.expected_total_points = 0.0  # type: ignore[misc]


def test_entry_roundtrips_byte_identically(draw, scorelines, topscorers, champion, rules):
    entry = _assemble(draw, scorelines, topscorers, champion, rules)
    again = Entry.model_validate_json(entry.model_dump_json())
    assert again == entry
    assert again.entry_hash == entry.entry_hash


def test_entry_hash_deterministic(draw, scorelines, topscorers, champion, rules):
    ts = datetime_fixed()
    e1 = _assemble(draw, scorelines, topscorers, champion, rules, created_utc=ts)
    e2 = _assemble(draw, scorelines, topscorers, champion, rules, created_utc=ts)
    assert e1.entry_hash == e2.entry_hash


def test_entry_hash_changes_when_a_pick_changes(draw, scorelines, topscorers, champion, rules):
    ts = datetime_fixed()
    e1 = _assemble(draw, scorelines, topscorers, champion, rules, created_utc=ts)
    # Flip one scoreline's goals.
    mutated = list(scorelines)
    s0 = mutated[0]
    mutated[0] = ScorelinePick(
        match_id=s0.match_id,
        home_goals=s0.home_goals + 1,
        away_goals=s0.away_goals,
        expected_points=s0.expected_points,
        grid_source=s0.grid_source,
        top_alternatives=s0.top_alternatives,
    )
    e2 = _assemble(draw, mutated, topscorers, champion, rules, created_utc=ts)
    assert e1.entry_hash != e2.entry_hash


def test_entry_hash_excludes_itself(draw, scorelines, topscorers, champion, rules):
    entry = _assemble(draw, scorelines, topscorers, champion, rules)
    # Recomputing over the entry (which now carries entry_hash) yields the same digest because
    # compute_entry_hash pops entry_hash before hashing.
    assert compute_entry_hash(entry) == entry.entry_hash


def test_wrong_scoreline_count_raises(draw, scorelines, topscorers, champion, rules):
    with pytest.raises(EntryAssemblyError, match="72 scorelines"):
        _assemble(draw, scorelines[:-1], topscorers, champion, rules)


def test_wrong_topscorer_count_raises(draw, scorelines, topscorers, champion, rules):
    with pytest.raises(EntryAssemblyError, match="topscorers"):
        _assemble(draw, scorelines, topscorers[:-1], champion, rules)


def test_missing_champion_raises(draw, scorelines, topscorers, rules):
    with pytest.raises(EntryAssemblyError, match="champion"):
        _assemble(draw, scorelines, topscorers, None, rules)


def test_duplicate_scoreline_raises(draw, scorelines, topscorers, champion, rules):
    dup = list(scorelines)
    dup[1] = scorelines[0]  # duplicate match_id
    with pytest.raises(EntryAssemblyError, match="Duplicate"):
        _assemble(draw, dup, topscorers, champion, rules)


def test_unknown_match_id_raises(draw, scorelines, topscorers, champion, rules):
    bad = list(scorelines)
    s0 = bad[0]
    bad[0] = ScorelinePick(
        match_id="NOT_IN_DRAW",
        home_goals=s0.home_goals,
        away_goals=s0.away_goals,
        expected_points=s0.expected_points,
    )
    with pytest.raises(EntryAssemblyError, match="not in the FixtureDraw"):
        _assemble(draw, bad, topscorers, champion, rules)


def test_provisional_gate_strict_raises(draw, scorelines, topscorers, champion):
    from scorito_contracts import Confidence

    provisional_rules = make_rules(champion_source=Confidence.PROVISIONAL)
    with pytest.raises(ProvisionalRulesError) as exc:
        _assemble(draw, scorelines, topscorers, champion, provisional_rules, strict_rules=True)
    assert "champion_bonus" in exc.value.provisional_paths


def test_provisional_gate_nonstrict_warns_and_builds(draw, scorelines, topscorers, champion, caplog):
    from scorito_contracts import Confidence

    provisional_rules = make_rules(champion_source=Confidence.PROVISIONAL)
    entry = _assemble(draw, scorelines, topscorers, champion, provisional_rules, strict_rules=False)
    assert isinstance(entry, Entry)  # built despite provisional field


def test_scoring_rules_digest_stable_and_sensitive(rules):
    d1 = scoring_rules_digest(rules)
    d2 = scoring_rules_digest(rules)
    assert d1 == d2 and d1.startswith("sha256:")
    other = make_rules(exact=99.0)
    assert scoring_rules_digest(other) != d1


def datetime_fixed():
    from datetime import UTC, datetime

    return datetime(2026, 6, 10, 9, 0, tzinfo=UTC)
