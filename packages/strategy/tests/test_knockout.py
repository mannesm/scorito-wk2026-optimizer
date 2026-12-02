"""Knockout-entry assembly + fill-sheet: champion locked (None), one scoreline per fixture, round-trip."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from scorito_contracts import (
    FixtureDraw,
    Match,
    Phase,
    Player,
    Position,
    ScorelinePick,
    ScoringRules,
    TeamRef,
    TopscorerPick,
    get_settings,
)
from scorito_strategy.assemble import assemble_entry
from scorito_strategy.errors import EntryAssemblyError
from scorito_strategy.fillsheet import parse_fill_sheet, render_fill_sheet


def _t(iso: str) -> TeamRef:
    return TeamRef(iso3=iso, display=iso, martj42_name=iso)


def _rules() -> ScoringRules:
    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


def _ko_fixtures(n: int) -> FixtureDraw:
    base = datetime(2026, 6, 28, 19, 0, tzinfo=UTC)
    ms = tuple(
        Match(match_id=f"R32_{i}", phase=Phase.R32, group=None, home=_t(f"H{i}"), away=_t(f"A{i}"),
              kickoff_utc=base, neutral=True)
        for i in range(n)
    )
    return FixtureDraw(matches=ms, groups={})


def _scorelines(fx: FixtureDraw) -> list[ScorelinePick]:
    return [
        ScorelinePick(match_id=m.match_id, home_goals=1, away_goals=0, expected_points=90.0)
        for m in fx.matches
    ]


def _topscorers(n: int = 4) -> list[TopscorerPick]:
    return [
        TopscorerPick(
            phase=Phase.R32,
            player=Player(
                player_id=f"p{i}", display=f"P{i}", team=_t("ESP"),
                position=Position.ATT, position_source="verified",
            ),
            expected_goals=0.8, expected_points=16.0,
        )
        for i in range(n)
    ]


def test_knockout_assembles_without_champion() -> None:
    fx = _ko_fixtures(2)
    e = assemble_entry(Phase.R32, _scorelines(fx), _topscorers(4), None, _rules(), fixtures=fx)
    assert e.champion is None
    assert len(e.scorelines) == 2 and len(e.topscorers) == 4
    # champion EV is NOT re-added in a knockout round (one-time bonus locked at group).
    assert e.expected_total_points == pytest.approx(2 * 90.0 + 4 * 16.0)


def test_knockout_underfilled_scorelines_raise() -> None:
    fx = _ko_fixtures(2)
    with pytest.raises(EntryAssemblyError):
        assemble_entry(Phase.R32, _scorelines(fx)[:1], _topscorers(4), None, _rules(), fixtures=fx)


def test_knockout_fillsheet_roundtrips() -> None:
    fx = _ko_fixtures(3)
    e = assemble_entry(Phase.R32, _scorelines(fx), _topscorers(4), None, _rules(), fixtures=fx)
    text = render_fill_sheet(e, fx)
    assert "R32 SCORELINES (3)" in text  # phase-aware header
    parsed = parse_fill_sheet(text)
    assert parsed.n_scorelines == 3
    assert {s[0] for s in parsed.scorelines} == {m.match_id for m in fx.matches}
    assert parsed.champion is None
    assert len(parsed.topscorers) == 4
