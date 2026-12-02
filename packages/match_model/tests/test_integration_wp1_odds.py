"""Cross-package integration: WP1 real odds fixture -> WP2 de-vig -> market ScoreGrid.

This exercises the surface the unit tests mocked (the adversarial review found the totals labels
and line were mismatched). Skips if scorito_data isn't installed (isolated WP2 runs).
"""

from __future__ import annotations

import json
import pathlib

import pytest

pytest.importorskip("scorito_data")

from scorito_contracts import GridSource  # noqa: E402
from scorito_data.odds import map_event_to_snapshot  # noqa: E402
from scorito_match_model.devig import devig  # noqa: E402
from scorito_match_model.invert import grid_from_devig  # noqa: E402

_FIXTURE = (
    pathlib.Path(__file__).resolve().parents[3]
    / "packages/data/tests/fixtures/odds/odds_fifa_sample.json"
)


def _events() -> list[dict]:
    return json.loads(_FIXTURE.read_text())


def test_real_fixture_devigs_to_normalized_1x2() -> None:
    ev = _events()[0]
    snap = map_event_to_snapshot(ev, "eu")
    dv = devig(snap, home_team=ev["home_team"], away_team=ev["away_team"])
    assert abs(dv.p_home + dv.p_draw + dv.p_away - 1.0) < 1e-9
    assert 0.0 < dv.p_over_2_5 < 1.0
    assert dv.total_line in (2.0, 2.25, 2.5, 2.75, 3.0)  # a real served line, not assumed 2.5


def test_real_fixture_inverts_to_market_grid_preserving_toto() -> None:
    # grid_from_devig already enforces 1X2 reproduction within reproduce_tol (else it raises); here we
    # assert the EV-critical invariant on top of that: the toto argmax (which result) is preserved.
    for ev in _events():
        snap = map_event_to_snapshot(ev, "eu")
        dv = devig(snap, home_team=ev["home_team"], away_team=ev["away_team"])
        grid = grid_from_devig(snap.match_id, dv)  # raises if 1X2 not reproduced within tol
        assert grid.source == GridSource.MARKET
        assert abs(grid.total_mass() - 1.0) < 1e-6
        market_toto = max(range(3), key=lambda i: (dv.p_home, dv.p_draw, dv.p_away)[i])
        grid_toto = max(range(3), key=lambda i: grid.home_draw_away()[i])
        assert grid_toto == market_toto  # the de-vig→invert→grid preserves the favored result
