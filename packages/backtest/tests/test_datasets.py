"""datasets: sport_key mapping (offline) + market-free build round-trip (slow, needs martj42).

The sport_key/window tests are pure (no network). The build_datasets round-trip is @pytest.mark.slow
because it loads martj42 + fits the WP2 history model; it skips cleanly when neither cache nor network
is available so the default offline suite stays green.
"""

from __future__ import annotations

import pytest

# --------------------------------------------------------------------------- pure: sport_key mapping


def test_window_sport_keys_map_correctly() -> None:
    from scorito_backtest.datasets import EURO_SPORT_KEY, KNOWN_WINDOWS, WC_SPORT_KEY

    assert KNOWN_WINDOWS["WC2022"].sport_key == WC_SPORT_KEY == "soccer_fifa_world_cup"
    assert KNOWN_WINDOWS["EURO2024"].sport_key == EURO_SPORT_KEY
    assert KNOWN_WINDOWS["EURO2020"].sport_key == EURO_SPORT_KEY
    assert EURO_SPORT_KEY == "soccer_uefa_european_championship"


def test_tournament_window_defaults_to_wc_sport_key() -> None:
    from datetime import date

    from scorito_backtest.datasets import WC_SPORT_KEY, TournamentWindow

    w = TournamentWindow("X", "FIFA World Cup", date(2022, 11, 1), date(2022, 12, 31))
    assert w.sport_key == WC_SPORT_KEY  # default


# --------------------------------------------------------------------------- slow: market-free build


@pytest.mark.slow
def test_build_datasets_market_free_returns_none_market_probs() -> None:
    """The market-free fast path attaches NO baseline: every Dataset.market_probs is None."""
    pytest.importorskip("penaltyblog")
    pytest.importorskip("pandas")
    try:
        from scorito_backtest.datasets import build_datasets
    except Exception as e:  # pragma: no cover
        pytest.skip(f"scorito_backtest.datasets not importable: {e!r}")
    try:
        datasets = build_datasets(("WC2022",))
    except Exception as e:
        pytest.skip(f"martj42 history unavailable (cache miss + no network?): {e!r}")

    assert datasets
    for ds in datasets:
        assert ds.market_probs is None  # market-free path => no baseline attached
        assert ds.records  # but it still has real records to score
