"""Tests for median-across-books scorer aggregation + the injury/suspension out-list."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest
from scorito_contracts import (
    Confidence,
    OddsQuote,
    OddsSnapshot,
    Phase,
    Player,
    Position,
    ScoringRules,
    TeamRef,
    get_settings,
)
from scorito_topscorers.config import TopscorersSettings
from scorito_topscorers.expected_goals import per_match_goal_rate
from scorito_topscorers.service import pick_topscorers
from scorito_topscorers.types import GoalEstimate

SCORER = "player_goal_scorer_anytime"


def _player(pid: str = "p", name: str = "Striker", pos: Position = Position.ATT) -> Player:
    t = TeamRef(iso3="ESP", display="Spain", martj42_name="Spain")
    return Player(player_id=pid, display=name, team=t, position=pos, position_source="verified")


def _multi_book_snap(name: str, odds: list[float]) -> OddsSnapshot:
    quotes = tuple(
        OddsQuote(market=SCORER, bookmaker=f"book{i}", outcomes={name: o, "Other": 4.0})
        for i, o in enumerate(odds)
    )
    return OddsSnapshot(
        match_id="m", pulled_at_utc=datetime(2026, 6, 28, tzinfo=UTC), region="eu", quotes=quotes
    )


def _lam(odds: float, overround: float = 0.06) -> float:
    p = (1.0 / odds) / (1.0 + overround)
    return -math.log(1.0 - p)


def test_median_aggregation_uses_median_price() -> None:
    snap = _multi_book_snap("Striker", [2.0, 6.0])  # median = 4.0
    est = per_match_goal_rate(
        _player(), snap, fallback_prior=None, settings=TopscorersSettings(scorer_aggregation="median")
    )
    assert est.backend == "market"
    assert est.expected_goals == pytest.approx(_lam(4.0), rel=1e-9)


def test_first_aggregation_is_legacy_single_book() -> None:
    snap = _multi_book_snap("Striker", [2.0, 6.0])  # first = 2.0
    est = per_match_goal_rate(
        _player(), snap, fallback_prior=None, settings=TopscorersSettings(scorer_aggregation="first")
    )
    assert est.expected_goals == pytest.approx(_lam(2.0), rel=1e-9)


class _FakeProvider:
    def __init__(self, goals: dict[str, float]) -> None:
        self._g = goals

    def estimate(self, player: Player, phase: Phase) -> GoalEstimate:  # noqa: ARG002
        return GoalEstimate(
            expected_goals=self._g[player.player_id], backend="market", confidence=Confidence.VERIFIED
        )


def test_exclude_player_ids_drops_them_from_selection() -> None:
    rules = ScoringRules.from_yaml(get_settings().scoring_rules_path)
    cands = [
        _player("a", "Alpha"),
        _player("b", "Bravo"),
        _player("c", "Charlie"),
    ]
    provider = _FakeProvider({"a": 1.0, "b": 0.9, "c": 0.8})
    settings = TopscorersSettings(exclude_player_ids=("b",))
    picks = pick_topscorers(Phase.GROUP, cands, rules, e_goals_provider=provider, settings=settings)
    chosen = {p.player.player_id for p in picks}
    assert "b" not in chosen
    assert chosen == {"a", "c"}  # excluded one never selected; the other two clear the floor
