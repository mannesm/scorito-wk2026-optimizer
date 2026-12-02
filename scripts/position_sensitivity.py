"""Topscorer position-sensitivity audit — manual-review helper (cache-only, $0).

Lists the top-N topscorer candidates with each one's market E[goals] and its EV under our position vs
every other position (the 4:2:1 multiplier). Because Scorito's position keys the multiplier, a wrong
label flips the pick: a player we call ATT who Scorito calls MID DOUBLES; a MID/DEF that Scorito ranks
lower halves. Use it to decide which players to verify against the Scorito app.

Cache-only (NETWORK_DISABLED is forced on): reads the committed grids snapshot + the write-once odds
cache, spends ZERO Odds-API credits. Re-run after any position edit or an odds refresh.

Usage:
    uv run python scripts/position_sensitivity.py --top 30
    uv run python scripts/position_sensitivity.py --top 50 --floor 0.20
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os

os.environ.setdefault("NETWORK_DISABLED", "1")  # cache-only; never spend credits from this tool

import structlog  # noqa: E402

# Silence the data/odds cache-hit chatter so the report is readable.
structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))

from scorito_contracts import (  # noqa: E402
    MarketKey,
    Phase,
    Position,
    Region,
    ScoringRules,
    get_settings,
    load_players,
)
from scorito_data import OddsBudget, ParquetCache, build_bundle, fetch_scorer_odds  # noqa: E402
from scorito_orchestration.odds_join import event_to_match  # noqa: E402
from scorito_topscorers import MarketEGoalsProvider  # noqa: E402


async def _provider() -> MarketEGoalsProvider:
    budget = OddsBudget()
    cache = ParquetCache()
    bundle = await build_bundle(
        want_odds=True,
        want_players=False,
        want_history=False,
        markets=[MarketKey.H2H, MarketKey.TOTALS],
        regions=[Region.EU],
        budget=budget,
        cache=cache,
    )
    e2m = event_to_match(bundle.fixtures, bundle.odds)
    snaps = await fetch_scorer_odds(
        [s.match_id for s in bundle.odds], region=Region.EU, budget=budget, cache=cache
    )
    by_team: dict[str, list] = {}
    for ss in snaps:
        m = e2m.get(ss.match_id)
        if m is None:
            continue
        by_team.setdefault(m.home.iso3, []).append(ss)
        by_team.setdefault(m.away.iso3, []).append(ss)
    # draw check from the grids carried on the bundle's score grids (via match_model would re-fetch;
    # cheapest is to recompute from the committed grids snapshot if present — else skip the draw report)
    return MarketEGoalsProvider(snapshots_by_team=by_team, group_match_count=3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="topscorer position-sensitivity audit (cache-only)")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--floor", type=float, default=0.25, help="min market E[goals] to list")
    args = ap.parse_args(argv)

    rules = ScoringRules.from_yaml(get_settings().scoring_rules_path)
    players = list(load_players())
    prov = asyncio.run(_provider())
    pg = {p: rules.per_goal_points(Phase.GROUP, p) for p in Position}

    rows = []
    for pl in players:
        try:
            eg = prov.estimate(pl, Phase.GROUP).expected_goals
        except Exception:
            eg = 0.0
        if eg < args.floor:
            continue
        pos = Position(pl.position)
        rows.append((pl, eg, pos, eg * pg[pos]))
    rows.sort(key=lambda r: -r[3])
    cut = rows[5][3] if len(rows) >= 6 else 0.0

    print(f"\nTOP {args.top} topscorer candidates  (E[g] floor {args.floor}; top-6 EV cutoff ~{cut:.1f})")
    print(f"{'#':>2} {'player':<22}{'team':<5}{'pos':<5}{'E[g]':>5}{'EVnow':>7}{'ATT':>6}{'MID':>6}{'DEF':>6}  flag")  # noqa: E501
    for i, (pl, eg, pos, ev) in enumerate(rows[: args.top], 1):
        evatt, evmid, evdef = eg * pg[Position.ATT], eg * pg[Position.MID], eg * pg[Position.DEF]
        flag = ""
        if pos == Position.ATT and max(evmid, evdef) >= cut > ev:
            flag = "HIDDEN VALUE if MID/DEF"
        elif ev >= cut and pos in (Position.DEF, Position.MID) and evatt < cut:
            flag = "drops if Scorito ranks lower"
        src = pl.position_source
        tag = " [verified]" if src == "scorito_verified" else ""
        print(
            f"{i:>2} {pl.display[:21]:<22}{pl.team.iso3:<5}{pos.value:<5}{eg:>5.2f}{ev:>7.1f}"
            f"{evatt:>6.1f}{evmid:>6.1f}{evdef:>6.1f}  {flag}{tag}"
        )
    print("\nNote: EV uses OUR position; ATT/MID/DEF columns show EV if Scorito classifies otherwise.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
