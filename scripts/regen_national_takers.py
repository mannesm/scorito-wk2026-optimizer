"""Regenerate the penalty / set-piece artifacts FROM the curated national_takers.yaml (VERIFIED 'who').

This REPLACES the Phase-2 LLM-reasoned 'who' with the human-curated, rotowire-sourced taker board.
It:
  1. loads config/national_takers.yaml + data/static/{players.csv, team_crosswalk.csv,
     player_setpiece_metrics.csv},
  2. resolves every taker name to a roster player_id WITHIN its (alias/exact-resolved) team — exact,
     then guarded SAME-TEAM fuzzy; collects + reports every unresolved (team, role, name),
  3. emits data/static/penalty_takers.csv (player_id, team_iso3, role, p_taker, conversion, source),
  4. regenerates players.csv flags (is_penalty_taker / is_set_piece_taker / flag_source) from the
     curated source + the TRUSTED-setpiece aerial-threat secondary, BACKING UP to players.csv.bak2
     (NOT clobbering the existing .bak), and
  5. writes docs/runs/national_takers_review.md (per team: resolved primary/backup + set-piece flags +
     unresolved names).

Offline + deterministic (no network, no LLM). Idempotent.

Usage:
    uv run python scripts/regen_national_takers.py            # write the artifacts
    uv run python scripts/regen_national_takers.py --dry-run  # resolve + report, no writes
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from scorito_contracts import get_settings
from scorito_data.national_takers import (
    ROLE_PENALTY_BACKUP,
    ROLE_PENALTY_PRIMARY,
    ROLE_SET_PIECE,
    CuratedFlagReview,
    NationalTakers,
    ResolveResult,
    apply_curated_flags,
    build_penalty_taker_rows,
    emit_penalty_takers_csv,
    load_national_takers,
    resolve_takers,
)
from scorito_data.setpiece_metrics import load_setpiece_metrics

CSV_FIELDS = [
    "player_id",
    "display",
    "team_iso3",
    "position",
    "position_source",
    "is_penalty_taker",
    "is_set_piece_taker",
    "flag_source",
]


def _load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _write_players(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def _team_display(team_rows: list[dict[str, str]]) -> dict[str, str]:
    return {r["iso3"]: r["display"] for r in team_rows}


def _write_review_md(
    path: Path,
    takers: NationalTakers,
    result: ResolveResult,
    flag_reviews: list[CuratedFlagReview],
    team_display: dict[str, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    resolved_by_team: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in result.resolved:
        resolved_by_team[r.team_iso3][r.role].append(f"{r.player_display} ({r.player_id})")
    unresolved_by_team: dict[str, list[str]] = defaultdict(list)
    for u in result.unresolved:
        key = u.team_iso3 or u.team
        unresolved_by_team[key].append(f"{u.role}: {u.name} ({u.reason})")

    setp_flag_by_team: dict[str, list[str]] = defaultdict(list)
    pen_flag_by_team: dict[str, list[str]] = defaultdict(list)
    for fr in flag_reviews:
        if fr.is_penalty_taker:
            pen_flag_by_team[fr.team_iso3].append(fr.player_display)
        if fr.is_set_piece_taker:
            tag = fr.player_display + (f" [aerial spg={fr.setpiece_goals:g}]"
                                       if "aerial_threat" in fr.roles and fr.setpiece_goals else "")
            setp_flag_by_team[fr.team_iso3].append(tag)

    n_pen = sum(1 for fr in flag_reviews if fr.is_penalty_taker)
    n_setp = sum(1 for fr in flag_reviews if fr.is_set_piece_taker)
    n_aerial = sum(1 for fr in flag_reviews if "aerial_threat" in fr.roles)

    lines = [
        "# National-team penalty / set-piece takers — curated regeneration",
        "",
        "Source: `config/national_takers.yaml` (rotowire 2026, VERIFIED-grade) resolved to roster "
        "`player_id`s. This REPLACES the Phase-2 LLM-reasoned 'who'. `flag_source = national_curated` "
        "is the grade that GATES the topscorer E[goals] penalty fold-in.",
        "",
        f"- teams: {len(takers.teams)}  |  resolved takers: {len(result.resolved)}  |  "
        f"unresolved: {len(result.unresolved)}",
        f"- players flagged penalty: {n_pen}  |  set-piece: {n_setp} "
        f"(of which {n_aerial} from the TRUSTED measured-setpiece aerial-threat secondary)",
        f"- meta p_taker: primary={takers.p_taker_primary}, backup={takers.p_taker_backup}",
        "",
    ]
    if result.unresolved:
        lines += ["## UNRESOLVED taker names (REPORTED + dropped — never cross-team guessed)", ""]
        for key in sorted(unresolved_by_team):
            lines.append(f"- **{key}**: " + "; ".join(unresolved_by_team[key]))
        lines.append("")
    else:
        lines += ["_All curated taker names resolved to a roster player._", ""]

    lines += [
        "## Per-team resolution",
        "",
        "| Team | Penalty primary | Penalty backup | Set-piece flagged (free_kick/corner + aerial) |",
        "| --- | --- | --- | --- |",
    ]
    for iso3 in sorted({r.team_iso3 for r in result.resolved} | set(pen_flag_by_team)):
        disp = team_display.get(iso3, iso3)
        primary = "; ".join(resolved_by_team[iso3].get(ROLE_PENALTY_PRIMARY, [])) or "-"
        backup = "; ".join(resolved_by_team[iso3].get(ROLE_PENALTY_BACKUP, [])) or "-"
        setp = "; ".join(sorted(setp_flag_by_team.get(iso3, []))) or "-"
        lines.append(f"| {disp} ({iso3}) | {primary} | {backup} | {setp} |")
    lines.append("")
    path.write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="resolve + report; no writes")
    args = parser.parse_args(argv)

    settings = get_settings()
    static = settings.static_dir
    players_csv = static / "players.csv"
    team_csv = static / "team_crosswalk.csv"
    for p in (players_csv, team_csv):
        if not p.exists():
            print(f"ERROR: {p} not found", file=sys.stderr)
            return 1

    takers = load_national_takers()
    player_rows = _load_rows(players_csv)
    team_rows = _load_rows(team_csv)
    metrics = load_setpiece_metrics()

    result = resolve_takers(takers, player_rows, team_rows)
    pt_rows = build_penalty_taker_rows(result, takers, metrics)
    updated_players, flag_reviews = apply_curated_flags(player_rows, result, metrics)

    n_pen_taker_rows = sum(1 for r in pt_rows if r.role in (ROLE_PENALTY_PRIMARY, ROLE_PENALTY_BACKUP))
    n_sp_taker_rows = sum(1 for r in pt_rows if r.role == ROLE_SET_PIECE)
    print("=== curated national takers regeneration ===")
    print(f"teams: {len(takers.teams)}  resolved: {len(result.resolved)}  "
          f"unresolved: {len(result.unresolved)}")
    print(f"penalty_takers.csv rows: {len(pt_rows)} "
          f"(penalty {n_pen_taker_rows}, set_piece {n_sp_taker_rows})")
    n_pen = sum(1 for fr in flag_reviews if fr.is_penalty_taker)
    n_setp = sum(1 for fr in flag_reviews if fr.is_set_piece_taker)
    n_aerial = sum(1 for fr in flag_reviews if "aerial_threat" in fr.roles)
    print(f"players flagged: penalty {n_pen}, set-piece {n_setp} (aerial-threat secondary {n_aerial})")
    if result.unresolved:
        print("UNRESOLVED (reported + dropped):")
        for u in result.unresolved:
            print(f"   {u.team_iso3 or u.team} {u.role} {u.name!r} ({u.reason})")
    else:
        print("UNRESOLVED: none (all curated taker names resolved)")

    if args.dry_run:
        print("\nDRY RUN: no files written.")
        return 0

    # 1) penalty_takers.csv
    pt_path = emit_penalty_takers_csv(pt_rows)
    # 2) players.csv — back up to .bak2 (NOT clobbering the existing .bak)
    bak2 = players_csv.with_suffix(".csv.bak2")
    shutil.copy2(players_csv, bak2)
    _write_players(players_csv, updated_players)
    # 3) review md
    review_md = settings.runs_dir / "national_takers_review.md"
    _write_review_md(review_md, takers, result, flag_reviews, _team_display(team_rows))

    print("\nwrote:")
    print(f"  {pt_path}")
    print(f"  {players_csv}  (backup: {bak2})")
    print(f"  {review_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
