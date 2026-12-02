"""History fallback smoke test (marked slow; penaltyblog fitting is comparatively slow).

Kept LIGHT per the WP2 spec: a tiny synthetic martj42-shaped frame, one fit, neutral-vs-non-neutral
assertion, and the min-history error path. Run with: pytest -m slow (or unmark to include).
"""

from __future__ import annotations

import datetime as dt

import pytest
from scorito_contracts import GridSource
from scorito_match_model import HistoryModel
from scorito_match_model.config import MatchModelSettings
from scorito_match_model.errors import HistoryFitError

from .conftest import make_match, team

pytestmark = pytest.mark.slow

# penaltyblog import is optional in the offline default run; skip cleanly if unavailable.
pytest.importorskip("penaltyblog")
pytest.importorskip("pandas")


def _synthetic_results():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    teams = ["United States", "Mexico", "Canada", "Netherlands"]
    base = dt.date(2018, 1, 1)
    rows = []
    for k in range(180):
        h, a = rng.choice(teams, 2, replace=False)
        rows.append(
            {
                "date": base + dt.timedelta(days=k * 7),
                "home_team": h,
                "away_team": a,
                "home_score": int(rng.poisson(1.6)),
                "away_score": int(rng.poisson(1.0)),
                "neutral": False,
            }
        )
    # one future fixture with NA scores -> must be filtered
    rows.append(
        {
            "date": dt.date(2026, 6, 15),
            "home_team": "United States",
            "away_team": "Netherlands",
            "home_score": np.nan,
            "away_score": np.nan,
            "neutral": True,
        }
    )
    return pd.DataFrame(rows)


def test_history_fit_and_grid_neutral_effect() -> None:
    settings = MatchModelSettings(history_min_matches=8, max_goals=10)
    model = HistoryModel.fit(_synthetic_results(), xi=0.0019, settings=settings)

    usa = team("USA", "United States")
    nld = team("NLD", "Netherlands")

    # host home game (neutral=False) vs the same fixture neutral (neutral=True)
    host_match = make_match("H", usa, nld, neutral=False)
    neutral_match = make_match("N", usa, nld, neutral=True)

    g_host = model.grid(host_match)
    g_neutral = model.grid(neutral_match)

    assert g_host.source == GridSource.HISTORY
    assert g_neutral.source == GridSource.HISTORY
    assert g_host.total_mass() == pytest.approx(1.0, abs=1e-9)
    # home advantage present only for the host game
    assert g_host.home_draw_away()[0] > g_neutral.home_draw_away()[0]


def test_history_min_matches_floor_raises() -> None:
    settings = MatchModelSettings(history_min_matches=1000)  # impossibly high floor
    model = HistoryModel.fit(_synthetic_results(), xi=0.0019, settings=settings)
    usa = team("USA", "United States")
    nld = team("NLD", "Netherlands")
    with pytest.raises(HistoryFitError, match="history_min_matches"):
        model.grid(make_match("X", usa, nld))


def test_empty_history_raises() -> None:
    import pandas as pd

    empty = pd.DataFrame(
        {"date": [], "home_team": [], "away_team": [], "home_score": [], "away_score": []}
    )
    with pytest.raises(HistoryFitError):
        HistoryModel.fit(empty)
