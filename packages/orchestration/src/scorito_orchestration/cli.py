"""`scorito` CLI: build-entry, refresh, backtest, reproduce."""

from __future__ import annotations

import argparse
import sys

import structlog
from scorito_contracts import Phase

log = structlog.get_logger(__name__)


def _print_summary(result, snapshot_dir) -> None:  # noqa: ANN001
    e = result.entry
    print("\n=== Scorito WK2026 entry ===")
    print(f"objective            : {e.objective}")
    print(f"expected_total_points: {e.expected_total_points:.1f}")
    print("  scorelines+standings+topscorers+champion (see sanity_panel.txt)")
    if e.champion:
        print(f"champion             : {e.champion.team.display} "
              f"(P={e.champion.p_champion:.3f}, EV={e.champion.expected_points:.1f})")
    print(f"odds market grids    : {result.odds_coverage}/{len(result.grids)}")
    print(f"entry_hash           : {e.entry_hash[:16]}")
    for n in result.notes:
        print(f"note                 : {n}")
    print(f"snapshot             : {snapshot_dir}")
    print(f"fill sheet           : {snapshot_dir}/fill_sheet.txt\n")


def _print_contrarian_summary(result, snapshot_dir) -> None:  # noqa: ANN001
    e = result.entry
    fs = result.field_sim
    print("\n=== Scorito WK2026 CONTRARIAN entry ===")
    print(f"objective            : {e.objective}  (jointopt functional: {result.functional})")
    print(f"expected_total_points: {e.expected_total_points:.1f}")
    if e.champion:
        own = "" if e.champion.ownership_estimate is None else (
            f", field_own={e.champion.ownership_estimate:.3f}")
        print(f"champion             : {e.champion.team.display} "
              f"(P={e.champion.p_champion:.3f}, EV={e.champion.expected_points:.1f}{own})")
    print(f"odds market grids    : {result.odds_coverage}/{len(result.grids)}")
    print(f"entry_hash           : {e.entry_hash[:16]}")

    def se(key: str) -> str:
        v = fs.mc_se.get(key)
        return "" if v is None else f" +/- {v:.4f} (MC SE)"

    print("\n--- FieldSimReport (DIRECTIONAL, see disclaimer) ---")
    print(f"p_win                : {fs.p_win:.4f}{se('p_win')}")
    print(f"expected_rank        : {fs.expected_rank:.2f}{se('expected_rank')}")
    # expected_prize is only meaningful when a prize table is in play (jointopt records its SE in mc_se
    # exactly then). For p_win there is no table -> show "n/a" rather than a misleading measured-looking 0.
    if "expected_prize" in fs.mc_se:
        print(f"expected_prize       : {fs.expected_prize:.2f}{se('expected_prize')}")
    else:
        print("expected_prize       : n/a (no prize table for this objective)")
    print(f"universes / opponents: {fs.n_universes} / {fs.n_opponents}")
    print(f"DISCLAIMER           : {fs.disclaimer}")
    for n in fs.leverage_notes:
        print(f"  leverage           : {n}")
    print(f"snapshot             : {snapshot_dir}")
    print(f"fill sheet           : {snapshot_dir}/fill_sheet.txt")
    print(f"field sim            : {snapshot_dir}/field_sim.json\n")


def cmd_build_entry(args: argparse.Namespace) -> int:
    # Knockout rounds (R32..FINAL): bracket comes from the live odds, no group standings, champion
    # locked at the group deadline (carried as None). Contrarian objectives are group-only for now.
    phase = Phase(args.phase)
    if phase is not Phase.GROUP:
        from .knockout import build_knockout_entry
        from .reproduce import snapshot

        if args.objective != "ev_points":
            print(
                f"note: contrarian objectives are group-only; building {phase.value} as ev_points.",
                file=sys.stderr,
            )
        exclude = tuple(getattr(args, "exclude_player_ids", None) or ())
        result = build_knockout_entry(
            phase, strict_rules=args.strict_rules, objective="ev_points", exclude_player_ids=exclude
        )
        out = snapshot(result)
        _print_summary(result, out)
        return 0

    # The DEFAULT (ev_points) path is the unchanged EV pipeline (main entry). Any other objective runs
    # the opt-in CONTRARIAN joint-optimizer path (additional entry) — additive, never touches the EV path.
    if args.objective == "ev_points":
        from .pipeline import build_group_entry
        from .reproduce import snapshot

        result = build_group_entry(
            objective=args.objective,
            strict_rules=args.strict_rules,
            champion_sims=args.champion_sims,
            want_scorer_odds=not args.no_scorer_odds,
        )
        out = snapshot(result)
        _print_summary(result, out)
        return 0

    from .contrarian import build_contrarian_entry
    from .reproduce import snapshot_contrarian

    result = build_contrarian_entry(
        objective=args.objective,
        strict_rules=args.strict_rules,
        champion_sims=args.champion_sims,
        want_scorer_odds=not args.no_scorer_odds,
        field_sims=args.field_sims,
        leverage=args.leverage,
        pool_profile=args.pool_profile,
        n_opponents=args.n_opponents,
    )
    out = snapshot_contrarian(result)
    _print_contrarian_summary(result, out)
    return 0


def cmd_refresh(args: argparse.Namespace) -> int:
    # Late refresh re-runs the pipeline (the odds cache is write-once; a true re-pull would clear it).
    print("refresh: re-running build-entry (clear data/cache/odds to force a fresh odds pull).")
    return cmd_build_entry(args)


def cmd_backtest(args: argparse.Namespace) -> int:
    try:
        from scorito_backtest import N1_DISCLAIMER, BacktestService
    except Exception as exc:  # noqa: BLE001
        print(f"backtest unavailable: {exc}", file=sys.stderr)
        return 2

    datasets = tuple(args.datasets) if getattr(args, "datasets", None) else ("WC2022",)
    diagram_dir = getattr(args, "diagram_dir", None)

    try:
        svc = BacktestService()
        verdict = svc.run_default_gate(datasets, diagram_dir=diagram_dir)
    except Exception as exc:  # noqa: BLE001 — surface the typed error, never a silent pass
        print(f"backtest gate ERRORED: {exc}", file=sys.stderr)
        return 2

    # RPS is the headline (WP7 §3): lead with per-dataset RPS, then Brier/log-loss.
    print("\n=== Scorito backtest gate ===")
    for r in verdict.reports:
        mkt = "" if r.vs_market_rps is None else f"  vs_market_rps={r.vs_market_rps:.4f}"
        print(
            f"{r.dataset:>10} : RPS={r.rps:.4f} (n={r.n_matches})  "
            f"Brier={r.brier:.4f}  logloss={r.log_loss:.4f}{mkt}"
        )
    for c in verdict.checks:
        flag = "PASS" if c.passed else "FAIL"
        kind = "" if c.blocking else " [informational]"
        print(f"  [{flag}] {c.name}{kind}: {c.detail}")
    print(f"\n{N1_DISCLAIMER}\n")
    print(f"backtest gate: {'PASS' if verdict.passed else 'FAIL'} "
          f"(digest={verdict.fixtures_digest})")
    return 0 if verdict.passed else 1


def cmd_reproduce(args: argparse.Namespace) -> int:
    from .reproduce import load_entry, verify_entry

    entry = load_entry(args.entry)
    ok = verify_entry(entry)
    print(f"entry {entry.entry_hash[:16]} reproducible: {ok}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scorito", description="Scorito WK2026 optimizer")
    sub = p.add_subparsers(dest="command", required=True)

    def add_build_opts(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--phase", default="GROUP",
            choices=["GROUP", "R32", "R16", "QF", "SF", "FINAL"],
            help="GROUP runs the group pipeline; R32..FINAL build a knockout-round entry from live odds",
        )
        sp.add_argument(
            "--exclude-player-ids", dest="exclude_player_ids", nargs="*", default=[],
            help="topscorer out-list: player_ids to exclude (injury/suspension; KO has no replacement)",
        )
        # DEFAULT ev_points = the unchanged EV pipeline (main entry). expected_rank / p_win run the
        # opt-in contrarian joint-optimizer path (additional entry).
        sp.add_argument("--objective", default="ev_points",
                        choices=["ev_points", "expected_rank", "p_win"])
        sp.add_argument("--strict-rules", dest="strict_rules", action="store_true", default=True)
        sp.add_argument("--no-strict-rules", dest="strict_rules", action="store_false")
        sp.add_argument("--champion-sims", type=int, default=20_000)
        sp.add_argument("--no-scorer-odds", action="store_true", default=False)
        # --- contrarian-only knobs (ignored by the ev_points path) ---
        sp.add_argument("--field-sims", type=int, default=4_000,
                        help="rich-universe CRN sims for the contrarian field sim (objective != ev_points)")
        sp.add_argument("--leverage", type=float, default=None,
                        help="max fraction of decision variables the contrarian tilt may flip off EV "
                             "(0..1); default = the pool_profile clamp")
        sp.add_argument("--pool-profile", dest="pool_profile", default="national",
                        choices=["national", "subleague"],
                        help="leverage regime: national (mild) vs subleague (aggressive)")
        sp.add_argument("--n-opponents", dest="n_opponents", type=int, default=200,
                        help="synthetic field size for the contrarian P(win)/E[prize] estimate")

    be = sub.add_parser("build-entry", help="build the group-stage entry")
    add_build_opts(be)
    be.set_defaults(func=cmd_build_entry)

    rf = sub.add_parser("refresh", help="late refresh: re-pull odds + rebuild")
    add_build_opts(rf)
    rf.set_defaults(func=cmd_refresh)

    bt = sub.add_parser("backtest", help="run the calibration backtest gate")
    bt.add_argument("--gate", action="store_true", default=False)
    bt.add_argument(
        "--datasets",
        nargs="+",
        default=["WC2022"],
        help="past tournaments to backtest (default: WC2022). e.g. --datasets WC2022 EURO2024",
    )
    bt.add_argument(
        "--diagram-dir",
        dest="diagram_dir",
        default=None,
        help="write reliability-diagram SVGs to this directory",
    )
    bt.set_defaults(func=cmd_backtest)

    rp = sub.add_parser("reproduce", help="verify a past entry snapshot")
    rp.add_argument("entry", help="path to a run dir or entry.json")
    rp.set_defaults(func=cmd_reproduce)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
