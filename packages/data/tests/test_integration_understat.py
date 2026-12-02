"""OPTIONAL live-network smoke test for the Understat ingest. Skipped by default.

Run explicitly with:  RUN_NETWORK_TESTS=1 ... pytest packages/data/tests/test_integration_understat.py
It hits understat.com's JSON API (free, no key). The autouse offline fixture sets NETWORK_DISABLED +
blocks sockets, so this is opt-in only. Understat is the data source for the penalty / set-piece
threat model (FBref is 403-blocked from servers — see fbref.py).
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_NETWORK_TESTS") != "1",
    reason="network test; set RUN_NETWORK_TESTS=1 to run",
)


def test_live_understat_epl_stats_and_situation(tmp_path) -> None:
    # opt-in: undo the offline guard for this test
    os.environ.pop("NETWORK_DISABLED", None)
    from scorito_data.cache import ParquetCache
    from scorito_data.understat import fetch_player_season_stats, fetch_player_situation

    cache = ParquetCache(root=tmp_path / "cache")
    df = fetch_player_season_stats("ENG-Premier League", "2025", cache=cache)
    assert len(df) > 100  # a populated league
    assert {"player_name", "pen_goals", "goals", "npg", "minutes"} <= set(df.columns)
    # penalty goals derived correctly: never negative, never > total goals
    assert (df["pen_goals"] >= 0).all()
    assert (df["pen_goals"] <= df["goals"]).all()

    # situation split for one known penalty taker (Haaland id=8260)
    sit = fetch_player_situation("8260", "2025", cache=cache)
    assert sit.pkatt >= sit.pen_goals >= 0
