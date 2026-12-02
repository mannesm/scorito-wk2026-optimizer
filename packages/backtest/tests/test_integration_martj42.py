"""SLOW integration: a real point-in-time walk-forward over martj42 international results using the
WP2 Dixon-Coles history model, fit STRICTLY per fold (no leakage).

Marked @pytest.mark.slow and excluded from the fast gate path. Requires penaltyblog + a martj42 cache
(or network). Skips cleanly (not fails) when neither is available, so the default offline suite stays
green and fast. This is the only test that touches the real model + real data.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

pytestmark = pytest.mark.slow


def _load_results_or_skip():
    pytest.importorskip("penaltyblog")
    pytest.importorskip("pandas")
    try:
        import asyncio

        from scorito_data.martj42 import load_history
    except Exception as e:  # pragma: no cover - import-time skip
        pytest.skip(f"scorito_data not importable: {e!r}")
    try:
        frames = asyncio.run(load_history())
    except Exception as e:
        pytest.skip(f"martj42 history unavailable (cache miss + no network?): {e!r}")
    return frames.results


def test_real_walk_forward_history_model_no_leakage():
    """Fit the WP2 history model per fold on STRICTLY-prior martj42 rows; score RPS; assert no leak.

    Kept tiny (a short recent window, ≤8 test matches) so the slow per-fold fit stays bounded.
    """
    import pandas as pd
    from scorito_backtest import walkforward
    from scorito_contracts import Match, Phase, TeamRef
    from scorito_match_model.history import HistoryModel

    results = _load_results_or_skip()  # NA-scored rows already filtered by the loader
    # Force plain-python-object/string dtypes (martj42 columns are strings, neutral is "TRUE"/"FALSE").
    full: pd.DataFrame = results.copy().astype(object)
    full["date"] = pd.to_datetime(full["date"]).dt.date

    def _parse_neutral(v) -> bool:
        return str(v).strip().lower() in {"true", "1", "yes"}

    # The WP2 history model casts the `neutral` column to int; martj42 ships it as "TRUE"/"FALSE"
    # strings, so coerce to 0/1 once up front (the production WP2 path receives an already-typed frame).
    full["neutral"] = full["neutral"].map(_parse_neutral).astype(int)

    mask = (full["date"] >= date(2024, 1, 1)) & (full["date"] <= date(2024, 3, 1))
    window = full.loc[mask].sort_values(by="date").head(8)
    if len(window) < 3:
        pytest.skip("too few martj42 matches in the chosen window for a meaningful walk-forward")

    recs: list[walkforward.MatchRecord] = []
    for i, row in enumerate(window.to_dict("records")):  # plain dict rows (pyright-friendly)
        d: date = row["date"]
        neutral = _parse_neutral(row["neutral"])
        m = Match(
            match_id=f"mj{i}",
            phase=Phase.GROUP,
            group=None,
            home=TeamRef(iso3="HOM", display=str(row["home_team"]), martj42_name=str(row["home_team"])),
            away=TeamRef(iso3="AWY", display=str(row["away_team"]), martj42_name=str(row["away_team"])),
            kickoff_utc=datetime(d.year, d.month, d.day, 18, 0, tzinfo=UTC),
            neutral=neutral,
        )
        recs.append(
            walkforward.MatchRecord(
                match=m,
                match_date=d,
                home_score=int(row["home_score"]),
                away_score=int(row["away_score"]),
                neutral=neutral,
            )
        )

    def history_predictor(match: Match, _train_records):
        # Fit DixonColes on ALL martj42 rows STRICTLY before this match's date (point-in-time).
        d = match.kickoff_utc.date()
        prior = full.loc[full["date"] < d]
        assert prior["date"].max() < d, "history training set leaked a future-dated match"
        model = HistoryModel.fit(prior, xi=0.0019, as_of=d)
        try:
            grid = model.grid(match)
        except Exception:
            # Either team below the min-history floor — return a neutral diffuse forecast (honest, no
            # leak) so the walk-forward still scores the covered matches.
            return (1 / 3, 1 / 3, 1 / 3)
        return grid.home_draw_away()

    report, folds = walkforward.evaluate(recs, history_predictor, dataset="MARTJ42_2024")

    assert 0.0 <= report.rps <= 1.0
    assert report.n_matches >= 1
    assert report.reliability_bins
    for f in folds:
        if f.train_max_date is not None:
            assert f.train_max_date < f.test_date
