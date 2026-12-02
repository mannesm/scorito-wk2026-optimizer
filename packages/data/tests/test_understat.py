"""Offline tests for the Understat parsers (PURE — no network; recorded fixtures only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scorito_data.errors import UnderstatError
from scorito_data.understat import (
    SituationGoals,
    _primary_position,
    parse_player_situation,
    parse_player_stats,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def test_parse_player_stats_derives_penalty_goals() -> None:
    payload = _load("understat_players_sample.json")
    df = parse_player_stats(payload, league="ENG-Premier League", season="2025")
    assert len(df) == 5
    by_name = {r["player_name"]: r for r in df.to_dict("records")}
    # pen_goals = goals - npg
    striker = by_name["Tomas Vardel"]
    assert striker["pen_goals"] == striker["goals"] - striker["npg"]
    assert striker["pen_goals"] >= 0
    mid = by_name["Davor Lindqvist"]
    assert mid["pen_goals"] == mid["goals"] - mid["npg"]
    # schema + types
    assert striker["league"] == "ENG-Premier League"
    assert striker["season"] == "2025"
    assert isinstance(striker["goals"], int)
    assert isinstance(striker["xg"], float)
    assert striker["position"] == "ATT"  # 'F S' -> ATT


def test_parse_player_stats_clamps_negative_penalties() -> None:
    payload = {"players": [{"id": "1", "player_name": "X", "goals": "2", "npg": "5"}]}
    df = parse_player_stats(payload, league="ENG-Premier League", season="2025")
    assert df.iloc[0]["pen_goals"] == 0  # never negative


def test_parse_player_stats_error_envelope_raises() -> None:
    with pytest.raises(UnderstatError, match="error envelope"):
        parse_player_stats({"error": {"error_code": 4}}, league="ENG-Premier League", season="2025")


def test_parse_player_stats_missing_players_list_raises() -> None:
    with pytest.raises(UnderstatError, match="missing a 'players' list"):
        parse_player_stats({"foo": 1}, league="ENG-Premier League", season="2025")


def test_parse_player_stats_malformed_record_raises() -> None:
    with pytest.raises(UnderstatError, match="malformed"):
        parse_player_stats({"players": [{"id": "1"}]}, league="ENG-Premier League", season="2025")


def test_parse_player_situation_picks_correct_season() -> None:
    payload = _load("understat_player_sample.json")  # synthetic player
    sit = parse_player_situation(payload, "9001", season="2025")
    assert isinstance(sit, SituationGoals)
    assert sit.understat_id == "9001"
    assert sit.season == "2025"
    # 2025: Penalty goals=3, shots(=PKatt)=4; no FK/SetPiece goals
    assert sit.pen_goals == 3
    assert sit.pkatt == 4
    assert sit.fk_goals == 0
    assert sit.setpiece_goals == 0  # SetPiece + FromCorner goals both 0


def test_parse_player_situation_absent_season_is_zero() -> None:
    payload = _load("understat_player_sample.json")
    sit = parse_player_situation(payload, "9001", season="1999")
    assert sit.pen_goals == 0 and sit.pkatt == 0 and sit.fk_goals == 0


def test_parse_player_situation_broken_payload_raises() -> None:
    with pytest.raises(UnderstatError, match="missing 'groups'"):
        parse_player_situation({"foo": 1}, "9001", season="2025")


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("GK", "GK"),
        ("GK S", "GK"),
        ("D S", "DEF"),
        ("M S", "MID"),
        ("F S", "ATT"),
        ("F M S", "ATT"),  # most attacking wins
        ("D M S", "MID"),
        ("", ""),
        ("S", ""),
    ],
)
def test_primary_position(code: str, expected: str) -> None:
    assert _primary_position(code) == expected
