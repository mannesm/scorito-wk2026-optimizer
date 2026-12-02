"""Run the vs-market RPS backtest on REAL historical pre-kickoff closing odds (P1).

Fetches the per-match pre-kickoff closing line for the named past tournaments (10x credits,
write-once cached so re-runs cost 0), de-vigs to a 1X2 market baseline, and reports the PAIRED
model-vs-market RPS: our point-in-time WP2 history model vs the de-vigged market over EXACTLY the
same covered matches. This is the honest "how far is our fallback model from the market" number
(the market-anchored production path trivially reproduces the market, so the gap measured here is
the history fallback's, by design — ADR-0003).

Usage:
    uv run python scripts/vs_market_backtest.py WC2022                 # one tournament
    uv run python scripts/vs_market_backtest.py WC2022 EURO2024 EURO2020 --max-credits 9000

Credits are hard-capped by OddsBudget; an over-budget fetch raises before any HTTP.
"""

from __future__ import annotations

import argparse
import sys

import structlog
from scorito_backtest.datasets import build_datasets_with_market
from scorito_backtest.service import BacktestService
from scorito_data.odds import OddsBudget

log = structlog.get_logger("vs_market_backtest")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="vs-market RPS backtest on historical closing odds")
    parser.add_argument("datasets", nargs="+", help="tournament windows, e.g. WC2022 EURO2024 EURO2020")
    parser.add_argument("--max-credits", type=int, default=9000, help="hard OddsBudget cap")
    args = parser.parse_args(argv)

    budget = OddsBudget(args.max_credits)
    datasets = build_datasets_with_market(tuple(args.datasets), budget=budget)

    svc = BacktestService()
    rows: list[tuple[str, float, float | None, float | None, int]] = []
    for ds in datasets:
        report, _folds, _diagram = svc.run_calibration(
            ds.name, ds.records, ds.predictor, market_probs=ds.market_probs
        )
        rows.append(
            (
                ds.name,
                report.rps,
                report.rps_market_subset,
                report.vs_market_rps,
                report.n_matches,
            )
        )

    print("\n=== vs-market RPS (lower is better) ===")
    print(f"{'dataset':<10} {'model(all)':>11} {'model(subset)':>14} {'market':>9} {'delta':>8} {'n':>4}")
    for name, rps_all, rps_sub, mkt, n in rows:
        sub_s = f"{rps_sub:.4f}" if rps_sub is not None else "  n/a "
        mkt_s = f"{mkt:.4f}" if mkt is not None else "  n/a "
        delta = (
            f"{rps_sub - mkt:+.4f}" if (rps_sub is not None and mkt is not None) else "  n/a "
        )
        print(f"{name:<10} {rps_all:>11.4f} {sub_s:>14} {mkt_s:>9} {delta:>8} {n:>4}")
    print(f"\ncredits spent this run: {budget.spent} (remaining cap: {budget.remaining})")
    print("delta > 0 => market beats our (history-fallback) model, as expected under ADR-0003.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
