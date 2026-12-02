"""Set the penalty / set-piece taker flags in players.csv by LLM REASONING over MEASURED metrics.

This is the Phase-2 live runner (REPLACES the rejected enrich_player_flags.py). It:
  1. loads data/static/players.csv (row order preserved) + data/static/player_setpiece_metrics.csv,
  2. builds, per team, a MEASURED-numbers dossier (TRUSTED rows, conf >= 0.85 only),
  3. for each of the 48 teams asks the cheap LLM to REASON over those numbers (one call/team) with
     BOUNDED CONCURRENCY (asyncio.gather over a semaphore — NOT 48 sequential),
  4. resolves each reasoned name back to a player_id (exact -> guarded fuzzy; drops unresolved),
  5. apply_reasoned_flags (PURE) at/above --min-confidence, stamping flag_source="data+llm_reasoned",
  6. BACKS UP players.csv, writes the enriched players.csv (with the flag_source column),
  7. writes docs/runs/setpiece_threats_review.md (the user's confirm list) + prints a summary.

The LLM is a REASONER over the supplied numbers, NEVER a fact source: the prompt forbids recall from
memory and forbids guessing when no player has data (see setpiece_reasoning._SYSTEM_PROMPT). A team
whose LLM call fails (transport / malformed JSON) is SKIPPED with a warning — its players keep their
existing flags, no corruption.

Usage:
    uv run python scripts/reason_setpiece_threats.py                       # live, conf>=0.6, 8-way
    uv run python scripts/reason_setpiece_threats.py --min-confidence 0.7
    uv run python scripts/reason_setpiece_threats.py --concurrency 8
    uv run python scripts/reason_setpiece_threats.py --dry-run             # no LLM, no writes
    uv run python scripts/reason_setpiece_threats.py --limit-teams ARG,FRA # debug subset

Requires LLM_API_KEY (and optionally LLM_BASE_URL / LLM_MODEL) in .env.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import structlog
from scorito_contracts import get_settings
from scorito_contracts.crosswalk import load_teams
from scorito_data.errors import LLMError
from scorito_data.llm import LLMClient
from scorito_data.setpiece_metrics import load_setpiece_metrics
from scorito_data.setpiece_reasoning import (
    ReasonedFlag,
    ReasonedReviewRecord,
    apply_reasoned_flags,
    build_team_dossier,
    match_reasoned_to_player,
    reason_team_threats,
)

log = structlog.get_logger("reason_setpiece_threats")

# the players.csv columns we (re)write, in order, with the new provenance column appended.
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


def _team_display_map() -> dict[str, str]:
    return {t.iso3: t.display for t in load_teams()}


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return str(int(value)) if value == int(value) else f"{value:g}"


def _write_review_md(path: Path, reviews: list[ReasonedReviewRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    reviews_sorted = sorted(
        reviews, key=lambda r: (r.team_iso3, -r.confidence, r.player_display)
    )
    lines = [
        "# Set-piece / penalty threat flags — reasoned from MEASURED metrics",
        "",
        "Source: cheap LLM REASONING over the Phase-1 measured numbers "
        "(`flag_source = data+llm_reasoned`); the LLM was forbidden from recalling takers from memory "
        "and given ONLY each player's measured penalty / free-kick / set-piece record. "
        "Confirm / correct before WP4 trusts these.",
        "",
        "Columns: pen = penalty goals/attempts, FKg = direct free-kick goals, "
        "SPg = set-piece goals, G = total goals, min = minutes (all MEASURED, club season).",
        "",
        "| Team | Player | Pos | Role | Pen flag | SP flag | Conf | Club | pen | FKg | SPg | G | min "
        "| LLM rationale (cites the numbers) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in reviews_sorted:
        pen_cell = f"{_fmt(r.pen_goals)}/{_fmt(r.pkatt)}"
        rationale = r.rationale.replace("|", "/").replace("\n", " ").strip()
        lines.append(
            f"| {r.team_iso3} | {r.player_display} | {r.position} | {r.role} | "
            f"{'yes' if r.is_penalty_taker else 'no'} | "
            f"{'yes' if r.is_set_piece_taker else 'no'} | {r.confidence:.2f} | "
            f"{r.club or '-'} | {pen_cell} | {_fmt(r.fk_goals)} | {_fmt(r.setpiece_goals)} | "
            f"{_fmt(r.gls)} | {_fmt(r.minutes)} | {rationale} |"
        )
    lines.append("")
    path.write_text("\n".join(lines))


def _reviews_from_flagged_rows(
    rows: list[dict[str, str]],
    metrics: dict[str, dict[str, str]],
    exclude_teams: set[str],
    existing_review_md: Path | None = None,
) -> list[ReasonedReviewRecord]:
    """Reconstruct review records from already-flagged players.csv rows (merge mode).

    Used when recovering a few teams without re-reasoning the rest. To keep the confirm list complete
    with FULL rationales, we re-parse the EXISTING review md (if present) and reuse its role /
    confidence / rationale per (team, player); rows not found there fall back to a placeholder. The
    freshly-reasoned teams (NOT in ``exclude_teams``) carry their full LLM rationale from this run.
    """
    prior = _parse_existing_review_md(existing_review_md) if existing_review_md else {}
    out: list[ReasonedReviewRecord] = []
    for r in rows:
        iso3 = (r.get("team_iso3") or "").strip()
        if iso3 in exclude_teams:
            continue
        pen = (r.get("is_penalty_taker") or "").strip().lower() in {"1", "true", "yes"}
        setp = (r.get("is_set_piece_taker") or "").strip().lower() in {"1", "true", "yes"}
        if not (pen or setp):
            continue
        pid = (r.get("player_id") or "").strip()
        display = (r.get("display") or "").strip()
        m = metrics.get(pid, {})
        club_raw = m.get("source_club")
        prior_row = prior.get((iso3, display))
        role = (
            prior_row[0]
            if prior_row
            else ("penalty_primary" if pen else "set_piece_goal_threat")
        )
        conf = prior_row[1] if prior_row else float("nan")
        rationale = (
            prior_row[2]
            if prior_row
            else "(from prior full run; rationale not recovered)"
        )
        out.append(
            ReasonedReviewRecord(
                team_iso3=iso3,
                player_id=pid,
                player_display=display,
                position=(r.get("position") or "").strip(),
                role=role,  # type: ignore[arg-type]
                confidence=conf,
                is_penalty_taker=pen,
                is_set_piece_taker=setp,
                rationale=rationale,
                club=str(club_raw).strip() if club_raw not in (None, "") else None,
                pen_goals=_to_float_csv(m.get("pen_goals")),
                pkatt=_to_float_csv(m.get("pkatt")),
                fk_goals=_to_float_csv(m.get("fk_goals")),
                setpiece_goals=_to_float_csv(m.get("setpiece_goals")),
                gls=_to_float_csv(m.get("gls")),
                minutes=_to_float_csv(m.get("min")),
            )
        )
    return out


def _parse_existing_review_md(path: Path) -> dict[tuple[str, str], tuple[str, float, str]]:
    """Parse a prior review md table -> {(team, player): (role, confidence, rationale)}.

    Best-effort: the table columns are fixed (Team|Player|Pos|Role|Pen|SP|Conf|Club|pen|FKg|SPg|G|min
    |rationale). Lines that don't match are skipped. Lets merge mode preserve full rationales.
    """
    out: dict[tuple[str, str], tuple[str, float, str]] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.startswith("| ") or line.startswith("| ---") or line.startswith("| Team"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 14:
            continue
        team, player, role, conf_s = cols[0], cols[1], cols[3], cols[6]
        rationale = cols[13]
        try:
            conf = float(conf_s)
        except ValueError:
            conf = float("nan")
        out[(team, player)] = (role, conf, rationale)
    return out


def _to_float_csv(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


async def _reason_one(
    iso3: str,
    dossier,  # noqa: ANN001 (TeamDossier; runtime-only import path keeps the runner light)
    client: LLMClient,
    sem: asyncio.Semaphore,
    executor: ThreadPoolExecutor,
    team_timeout: float,
) -> tuple[str, list[ReasonedFlag] | None]:
    """Reason one team under the concurrency semaphore. Returns (iso3, flags) or (iso3, None) on skip.

    ``LLMClient.chat_json`` is synchronous (httpx.Client) so we offload it to ``executor``; the
    semaphore bounds the number of concurrent in-flight calls. A HARD ``team_timeout`` ceiling
    (``asyncio.wait_for``) guarantees a single hung connection can NEVER block the whole batch — the
    httpx per-call timeout should fire first, but a half-open socket that ignores it is bounded here.
    A timed-out call's worker thread is abandoned (the dedicated executor is shut down with
    ``wait=False`` at the end), its result discarded, and the team skipped — no hang at exit.
    """
    loop = asyncio.get_running_loop()
    async with sem:
        try:
            fut = loop.run_in_executor(executor, lambda: reason_team_threats(dossier, client=client))
            flags = await asyncio.wait_for(fut, timeout=team_timeout)
            return iso3, flags
        except TimeoutError:
            log.warning("reason.team_timeout", team=iso3, team_timeout_s=team_timeout)
            return iso3, None
        except LLMError as exc:
            log.warning("reason.team_skipped", team=iso3, error=str(exc)[:200])
            return iso3, None
        except Exception as exc:  # noqa: BLE001 — defense-in-depth: one team must NEVER crash the batch
            log.warning(
                "reason.team_unexpected_error",
                team=iso3,
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )
            return iso3, None


async def _run_reasoning(
    dossiers: dict[str, object],
    client: LLMClient,
    concurrency: int,
    team_timeout: float,
) -> tuple[dict[str, list[ReasonedFlag]], list[str]]:
    """Run the per-team reasoning with bounded concurrency. Returns (flags_by_team, skipped_teams).

    Uses a DEDICATED ThreadPoolExecutor (not the default one ``asyncio.run`` joins at shutdown) so a
    thread stuck in a hung socket read cannot block the program from exiting: we shut it down with
    ``wait=False`` + ``cancel_futures=True`` and let the interpreter reap the daemon-equivalent thread.
    """
    sem = asyncio.Semaphore(concurrency)
    # one worker per concurrent slot + a small margin for abandoned (timed-out) threads.
    executor = ThreadPoolExecutor(max_workers=concurrency + 2, thread_name_prefix="reason")
    try:
        tasks = [
            _reason_one(iso3, d, client, sem, executor, team_timeout)
            for iso3, d in dossiers.items()
        ]
        results = await asyncio.gather(*tasks)
    finally:
        # do NOT wait on possibly-hung worker threads (wait=False); cancel queued work.
        executor.shutdown(wait=False, cancel_futures=True)
    flags_by_team: dict[str, list[ReasonedFlag]] = {}
    skipped: list[str] = []
    for iso3, flags in results:
        if flags is None:
            skipped.append(iso3)
        else:
            flags_by_team[iso3] = flags
    return flags_by_team, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-confidence", type=float, default=0.6)
    parser.add_argument(
        "--concurrency", type=int, default=8, help="max in-flight LLM calls (default 8)"
    )
    parser.add_argument(
        "--timeout", type=float, default=30.0, help="per-call HTTP timeout seconds (default 30)"
    )
    parser.add_argument(
        "--max-retries", type=int, default=2, help="retries per call on transport/5xx (default 2)"
    )
    parser.add_argument(
        "--team-timeout",
        type=float,
        default=100.0,
        help="HARD per-team ceiling seconds; a hung call can never block the batch (default 100)",
    )
    parser.add_argument(
        "--limit-teams", type=str, default="", help="comma-separated iso3 subset (debug/recovery)"
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="RECOVERY: only (re)flag --limit-teams; PRESERVE all other teams' flags + flag_source, "
        "do NOT overwrite players.csv.bak, and rebuild the review md from existing + new flags. "
        "Use after a full run left a few teams timed out.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="no LLM, no writes; list teams + dossier sizes"
    )
    args = parser.parse_args(argv)
    if args.merge and not args.limit_teams:
        print("ERROR: --merge requires --limit-teams (the teams to recover).", file=sys.stderr)
        return 1

    settings = get_settings()
    players_csv = settings.static_dir / "players.csv"
    if not players_csv.exists():
        print(f"ERROR: {players_csv} not found", file=sys.stderr)
        return 1

    rows = _load_rows(players_csv)
    metrics = load_setpiece_metrics()
    team_display = _team_display_map()

    # group (player_id, display, position) by team, preserving order
    teams: dict[str, list[tuple[str, str, str]]] = {}
    for row in rows:
        iso3 = (row.get("team_iso3") or "").strip()
        teams.setdefault(iso3, []).append(
            (
                (row.get("player_id") or "").strip(),
                (row.get("display") or "").strip(),
                (row.get("position") or "").strip(),
            )
        )

    limit = {t.strip().upper() for t in args.limit_teams.split(",") if t.strip()}
    if limit:
        teams = {k: v for k, v in teams.items() if k in limit}

    # build dossiers (PURE)
    dossiers: dict[str, object] = {}
    for iso3 in sorted(teams):
        dossiers[iso3] = build_team_dossier(
            iso3, team_display.get(iso3, iso3), teams[iso3], metrics
        )

    n_with_data_total = sum(
        len(d.players_with_data) for d in dossiers.values()  # type: ignore[attr-defined]
    )
    print(
        f"Loaded {len(rows)} players across {len(teams)} teams; "
        f"{n_with_data_total} have TRUSTED measured metrics."
    )
    no_data_teams = [
        iso3
        for iso3, d in dossiers.items()
        if len(d.players_with_data) == 0  # type: ignore[attr-defined]
    ]

    if args.dry_run:
        for iso3 in sorted(dossiers):
            d = dossiers[iso3]
            print(f"  {iso3}: {len(d.players)} players, "  # type: ignore[attr-defined]
                  f"{len(d.players_with_data)} with data")  # type: ignore[attr-defined]
        print(f"\nDRY RUN: would make {len(dossiers)} LLM calls "
              f"(concurrency={args.concurrency}). No writes.")
        if no_data_teams:
            print(f"Teams with NO measured data: {', '.join(sorted(no_data_teams))}")
        return 0

    client = LLMClient(timeout_s=args.timeout, max_retries=args.max_retries)
    if not client.api_key:
        print("ERROR: LLM_API_KEY not set (.env). Cannot run live reasoning.", file=sys.stderr)
        return 1
    print(
        f"Using model={client.model} base_url={client.base_url} "
        f"concurrency={args.concurrency} timeout={args.timeout}s"
    )

    t0 = time.monotonic()
    flags_by_team, skipped_teams = asyncio.run(
        _run_reasoning(dossiers, client, args.concurrency, args.team_timeout)
    )
    elapsed = time.monotonic() - t0

    # resolve reasoned names back to player_ids, per team roster (drops unresolved)
    by_player: dict[str, list[ReasonedFlag]] = {}
    n_resolved = 0
    n_dropped = 0
    for iso3, flags in flags_by_team.items():
        roster = teams[iso3]
        for flag in flags:
            pid = match_reasoned_to_player(flag, roster)
            if pid is None:
                n_dropped += 1
                continue
            by_player.setdefault(pid, []).append(flag)
            n_resolved += 1

    review_md = settings.runs_dir / "setpiece_threats_review.md"
    if args.merge:
        # RECOVERY: apply ONLY to the limited teams' rows; every OTHER row passes through unchanged so
        # the prior full run's flags + flag_source are preserved. Do NOT touch players.csv.bak.
        limited_rows = [r for r in rows if (r.get("team_iso3") or "").strip() in limit]
        applied_limited, new_reviews = apply_reasoned_flags(
            limited_rows, by_player, metrics=metrics, min_confidence=args.min_confidence
        )
        applied_by_id = {r["player_id"]: r for r in applied_limited}
        updated_rows = [
            applied_by_id.get((r.get("player_id") or "").strip(), dict(r)) for r in rows
        ]
        # rebuild the review md: existing flagged rows (non-limited teams, rationales preserved from
        # the existing md) + the freshly reasoned recovery teams.
        prior_reviews = _reviews_from_flagged_rows(
            rows, metrics, exclude_teams=limit, existing_review_md=review_md
        )
        reviews = prior_reviews + new_reviews
        backup = None  # merge mode never overwrites the clean baseline backup
        _write_rows(players_csv, updated_rows)
    else:
        updated_rows, reviews = apply_reasoned_flags(
            rows, by_player, metrics=metrics, min_confidence=args.min_confidence
        )
        # back up then write
        backup = players_csv.with_suffix(".csv.bak")
        shutil.copy2(players_csv, backup)
        _write_rows(players_csv, updated_rows)

    _write_review_md(review_md, reviews)

    n_pen = sum(1 for r in updated_rows if r.get("is_penalty_taker") == "true")
    n_setp = sum(1 for r in updated_rows if r.get("is_set_piece_taker") == "true")
    print("\n=== set-piece / penalty reasoning summary ===")
    print(f"teams reasoned:       {len(flags_by_team)} / {len(teams)}")
    if skipped_teams:
        print(f"teams skipped (LLM):  {', '.join(sorted(skipped_teams))}")
    if no_data_teams:
        print(f"teams with NO data:   {', '.join(sorted(no_data_teams))}")
    print(f"flags resolved:       {n_resolved}  (dropped unresolved: {n_dropped})")
    print(f"penalty flags set:    {n_pen}")
    print(f"set-piece flags set:  {n_setp}")
    print(f"review rows:          {len(reviews)}")
    print(f"runtime:              {elapsed:.1f}s")
    if backup is not None:
        print(f"backup written:       {backup}")
    else:
        print("backup:               (merge mode — players.csv.bak preserved unchanged)")
    print(f"enriched csv:         {players_csv}")
    print(f"review markdown:      {review_md}")
    return 0


if __name__ == "__main__":
    _rc = main()
    # All work (CSV + review md) is flushed by here. Use os._exit to avoid the interpreter's
    # at-exit join on any worker thread still stuck in a hung socket read (a timed-out team whose
    # connection ignored the httpx timeout) — that join would otherwise hang the process forever.
    sys.stdout.flush()
    sys.stderr.flush()
    import os

    os._exit(_rc)
