"""OPTIONAL live-network integration smoke test. Skipped by default.

Run explicitly with:  RUN_NETWORK_TESTS=1 ... pytest packages/data/tests/test_integration_network.py
It hits raw.githubusercontent.com (martj42, CC0, no key, free) — NOT the paid Odds API.
The autouse offline fixture sets NETWORK_DISABLED + blocks sockets, so this is opt-in only.
"""

from __future__ import annotations

import os
from datetime import date

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_NETWORK_TESTS") != "1",
    reason="network test; set RUN_NETWORK_TESTS=1 to run",
)


async def test_live_martj42_fixture_draw(tmp_path) -> None:
    # opt-in: undo the offline guard for this test
    os.environ.pop("NETWORK_DISABLED", None)
    from scorito_data.cache import ParquetCache
    from scorito_data.martj42 import load_fixture_draw

    cache = ParquetCache(root=tmp_path / "cache")
    draw = await load_fixture_draw(as_of=date.today(), cache=cache)
    assert len(draw.matches) == 72
    assert sorted(draw.groups.keys()) == list("ABCDEFGHIJKL")
