"""Offline guarantee (AC#9) + the contrarian_value_report edge diagnostic surface."""

from __future__ import annotations

import sys

import pytest
from scorito_contracts import Phase, Position
from scorito_topscorers.config import TopscorersSettings
from scorito_topscorers.service import MarketEGoalsProvider, contrarian_value_report

from .conftest import player, scorer_snapshot


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC#9: any socket use anywhere in this module fails — proves the suite is fully offline."""
    import socket

    def _no_net(*_a, **_k):  # noqa: ANN002, ANN003
        raise RuntimeError("network access is forbidden in the topscorers test suite")

    monkeypatch.setattr(socket, "socket", _no_net)
    # also defang any accidental httpx import path
    if "httpx" in sys.modules:
        monkeypatch.setattr(sys.modules["httpx"], "Client", _no_net, raising=False)


def test_full_pipeline_runs_offline(real_rules, fav) -> None:
    striker = player("st", "Star Striker", fav, Position.ATT)
    pen_def = player("pd", "Penalty Defender", fav, Position.DEF, pen=True)
    snap = scorer_snapshot("M", {"Star Striker": 1.8, "Penalty Defender": 4.5})
    egp = MarketEGoalsProvider(snapshots_by_team={fav.iso3: [snap]}, group_match_count=3)
    report = contrarian_value_report(
        Phase.GROUP, [striker, pen_def], real_rules,
        e_goals_provider=egp, settings=TopscorersSettings(),
    )
    # the penalty-taking defender is surfaced as edge value despite lower goal rate
    assert any(r.player.player_id == "pd" for r in report.edge_players)
    assert report.top_attacker_expected_points > 0.0
    # and on EV the edge DEF beats the star striker (the whole thesis)
    assert report.edge_players[0].expected_points > report.top_attacker_expected_points
