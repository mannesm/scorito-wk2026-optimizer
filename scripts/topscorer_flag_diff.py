"""DECISION DIFF: how the reasoned penalty / set-piece flags change the topscorer decisions.

This is the "how does it influence our decisions" deliverable. It runs the GROUP-phase topscorer
ranking + selection TWICE on the SAME candidates with the SAME E[goals] — once with every flag OFF
(the baseline), once with the populated flags — and reports what changed:

  * NEW EDGE candidates: DEF/MID penalty/set-piece takers that ``_is_edge_candidate`` surfaces ONLY
    once flagged (the whole point — the flags ACTIVATE the edge gate, ev.py line ~88), and
  * SELECTION changes: players added to / dropped from the selected topscorer slate.

E[goals] is held CONSTANT across both runs (a deterministic position-prior provider, no odds credits,
fully offline) so the diff isolates the FLAGS' effect on the ranking / edge-surfacing, NOT a change in
the goal estimate. (Edge-surfacing, not slate churn, is the expected headline: selection is EV-ranked
and the 4:2:1 multiplier already orders by position, so a flag changes WHO is a flagged edge candidate
more than it changes the top-N EV order — both are reported.)

The core ``compute_flag_diff`` is PURE (takes two player tuples + a provider) so it is unit-tested
offline. The ``main`` runner loads players.csv (flagged) vs players.csv.bak (baseline) — or strips the
flags from a single file when no .bak exists — and prints the diff.

No odds credits are spent: E[goals] comes from each player's MEASURED club-season goal rate
(``data/static/player_setpiece_metrics.csv``, TRUSTED rows only), held CONSTANT across both runs, so
the diff isolates the FLAGS' effect — not a change in the goal estimate.

Usage:
    uv run python scripts/topscorer_flag_diff.py            # players.csv vs players.csv.bak
    uv run python scripts/topscorer_flag_diff.py --top 40
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from scorito_contracts import Confidence, Phase, Player, ScoringRules, get_settings
from scorito_contracts.crosswalk import load_players
from scorito_data.setpiece_metrics import TRUSTED_CONFIDENCE, load_setpiece_metrics
from scorito_topscorers import (
    PenaltyFoldinProvider,
    TopscorersSettings,
    load_penalty_takers,
    pick_topscorers,
    rank_candidates,
)
from scorito_topscorers.interface import EGoalsProvider
from scorito_topscorers.types import GoalEstimate


def _unflag(player: Player) -> Player:
    """Return a copy of ``player`` with both taker flags cleared (the baseline)."""
    return player.model_copy(update={"is_penalty_taker": False, "is_set_piece_taker": False})


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


class MeasuredEGoalsProvider:
    """E[goals | GROUP] from each player's MEASURED club-season rate, CONSTANT across both runs.

    For a player with TRUSTED metrics (match_confidence >= 0.85): E[goals/match] = total_goals/minutes
    * 90 (a per-90 club rate, capped), then * expected group matches. Players without trusted metrics
    fall back to a small position prior. This depends ONLY on player_id (not the flags), so it is
    identical in the flagged and baseline runs — the diff isolates the flags' effect. No odds, offline.
    """

    def __init__(
        self,
        metrics: Mapping[str, Mapping[str, object]],
        *,
        group_matches: int,
        per90_cap: float = 1.2,
        settings: TopscorersSettings | None = None,
    ) -> None:
        self._metrics = metrics
        self._group_matches = group_matches
        self._per90_cap = per90_cap
        self._settings = settings or TopscorersSettings()

    def _per_match_rate(self, player: Player) -> float:
        row = self._metrics.get(player.player_id)
        conf = _to_float(row.get("match_confidence")) if row else None
        gls = _to_float(row.get("gls")) if row else None
        minutes = _to_float(row.get("min")) if row else None
        if row and conf is not None and conf >= TRUSTED_CONFIDENCE and gls is not None and minutes:
            if minutes <= 0:
                return self._settings.prior_for_position(player.position.value)
            per90 = min(gls / minutes * 90.0, self._per90_cap)
            return per90  # one club match ~ one international match (a proxy rate)
        return self._settings.prior_for_position(player.position.value)

    def estimate(self, player: Player, phase: Phase) -> GoalEstimate:
        e_goals = self._per_match_rate(player) * float(self._group_matches)
        return GoalEstimate(
            expected_goals=e_goals,
            backend="fbref_xg",
            confidence=Confidence.PROVISIONAL,
            expected_matches=float(self._group_matches),
            note="measured club per-90 rate (offline, constant across flag runs)",
        )


@dataclass(frozen=True)
class EdgeRow:
    player_id: str
    display: str
    team_iso3: str
    position: str
    expected_goals: float
    expected_points: float
    is_penalty_taker: bool
    is_set_piece_taker: bool


@dataclass(frozen=True)
class FlagDiff:
    """The decision diff: new edge candidates + selection adds/drops, baseline vs flagged."""

    phase: Phase
    new_edge: tuple[EdgeRow, ...] = ()        # edge ONLY in the flagged run (surfaced by a flag)
    lost_edge: tuple[EdgeRow, ...] = ()        # edge in baseline but not flagged (shouldn't happen)
    selection_added: tuple[EdgeRow, ...] = ()  # selected in flagged run, not in baseline
    selection_dropped: tuple[EdgeRow, ...] = ()  # selected in baseline, not in flagged run
    baseline_edge_count: int = 0
    flagged_edge_count: int = 0
    flagged_edge: tuple[EdgeRow, ...] = field(default=())  # all edge rows in the flagged run


def _edge_row(r) -> EdgeRow:  # noqa: ANN001 (PlayerGoalEstimate)
    return EdgeRow(
        player_id=r.player.player_id,
        display=r.player.display,
        team_iso3=r.player.team.iso3,
        position=r.player.position.value,
        expected_goals=round(r.expected_goals, 4),
        expected_points=round(r.expected_points, 3),
        is_penalty_taker=r.player.is_penalty_taker,
        is_set_piece_taker=r.player.is_set_piece_taker,
    )


def compute_flag_diff(
    flagged: Sequence[Player],
    baseline: Sequence[Player],
    rules: ScoringRules,
    *,
    provider: EGoalsProvider,
    phase: Phase = Phase.GROUP,
    settings: TopscorersSettings | None = None,
) -> FlagDiff:
    """PURE: rank + select both rosters with the SAME provider; diff edge-surfacing + selection.

    ``flagged`` and ``baseline`` must be the SAME players (same player_ids) differing only in the
    taker flags. The provider's E[goals] is therefore identical for a given player across both runs,
    so any change in edge-surfacing / selection is attributable to the flags alone.
    """
    settings = settings or TopscorersSettings()

    flagged_rank = rank_candidates(phase, flagged, rules, e_goals_provider=provider, settings=settings)
    base_rank = rank_candidates(phase, baseline, rules, e_goals_provider=provider, settings=settings)

    flagged_edge = {r.player.player_id: r for r in flagged_rank if r.is_edge}
    base_edge = {r.player.player_id: r for r in base_rank if r.is_edge}

    new_edge = [flagged_edge[pid] for pid in flagged_edge if pid not in base_edge]
    lost_edge = [base_edge[pid] for pid in base_edge if pid not in flagged_edge]
    new_edge.sort(key=lambda r: r.expected_points, reverse=True)
    lost_edge.sort(key=lambda r: r.expected_points, reverse=True)

    # selection diff (the actual picked slate). pick_topscorers selects rules.topscorer_count(phase).
    flagged_pick_ids = {p.player.player_id for p in pick_topscorers(
        phase, flagged, rules, e_goals_provider=provider, settings=settings)}
    base_pick_ids = {p.player.player_id for p in pick_topscorers(
        phase, baseline, rules, e_goals_provider=provider, settings=settings)}

    rank_by_id = {r.player.player_id: r for r in flagged_rank}
    base_rank_by_id = {r.player.player_id: r for r in base_rank}
    added = [rank_by_id[pid] for pid in flagged_pick_ids - base_pick_ids]
    dropped = [base_rank_by_id[pid] for pid in base_pick_ids - flagged_pick_ids]
    added.sort(key=lambda r: r.expected_points, reverse=True)
    dropped.sort(key=lambda r: r.expected_points, reverse=True)

    all_flagged_edge = sorted(
        flagged_edge.values(), key=lambda r: r.expected_points, reverse=True
    )

    return FlagDiff(
        phase=phase,
        new_edge=tuple(_edge_row(r) for r in new_edge),
        lost_edge=tuple(_edge_row(r) for r in lost_edge),
        selection_added=tuple(_edge_row(r) for r in added),
        selection_dropped=tuple(_edge_row(r) for r in dropped),
        baseline_edge_count=len(base_edge),
        flagged_edge_count=len(flagged_edge),
        flagged_edge=tuple(_edge_row(r) for r in all_flagged_edge),
    )


# --------------------------------------------------------------------------- penalty fold-in diff


@dataclass(frozen=True)
class FoldinDiff:
    """The pick diff WITHOUT vs WITH the curated penalty E[goals] fold-in (same flagged roster).

    The fold-in CHANGES the goal estimate (it ADDS a penalty E[goals] term to no-market penalty
    takers), so unlike ``compute_flag_diff`` this DOES move the selected slate: a verified
    penalty-taking DEF/MID with NO market price gains E[goals] and can enter the picks.
    """

    phase: Phase
    selection_added: tuple[EdgeRow, ...] = ()    # picked WITH the fold-in, not WITHOUT
    selection_dropped: tuple[EdgeRow, ...] = ()  # picked WITHOUT, displaced WITH the fold-in
    boosted: tuple[EdgeRow, ...] = ()            # players whose E[goals] the fold-in increased
    without_pick_ids: tuple[str, ...] = ()
    with_pick_ids: tuple[str, ...] = ()


def compute_foldin_diff(
    flagged: Sequence[Player],
    rules: ScoringRules,
    *,
    without_provider: EGoalsProvider,
    with_provider: EGoalsProvider,
    phase: Phase = Phase.GROUP,
    settings: TopscorersSettings | None = None,
) -> FoldinDiff:
    """PURE: rank + select the SAME flagged roster under two providers (no fold-in vs fold-in).

    ``without_provider`` is the model-fallback E[goals]; ``with_provider`` wraps it with the curated
    penalty fold-in. Returns the slate add/drop + the boosted players (E[goals] increased).
    """
    settings = settings or TopscorersSettings()
    rank_without = {
        r.player.player_id: r
        for r in rank_candidates(phase, flagged, rules, e_goals_provider=without_provider, settings=settings)
    }
    rank_with = {
        r.player.player_id: r
        for r in rank_candidates(phase, flagged, rules, e_goals_provider=with_provider, settings=settings)
    }
    pick_without = {
        p.player.player_id
        for p in pick_topscorers(phase, flagged, rules, e_goals_provider=without_provider, settings=settings)
    }
    pick_with = {
        p.player.player_id
        for p in pick_topscorers(phase, flagged, rules, e_goals_provider=with_provider, settings=settings)
    }
    added = [rank_with[pid] for pid in pick_with - pick_without]
    dropped = [rank_without[pid] for pid in pick_without - pick_with]
    boosted = [
        rank_with[pid]
        for pid in rank_with
        if pid in rank_without
        and rank_with[pid].expected_goals - rank_without[pid].expected_goals > 1e-9
    ]
    added.sort(key=lambda r: r.expected_points, reverse=True)
    dropped.sort(key=lambda r: r.expected_points, reverse=True)
    boosted.sort(key=lambda r: r.expected_points, reverse=True)
    return FoldinDiff(
        phase=phase,
        selection_added=tuple(_edge_row(r) for r in added),
        selection_dropped=tuple(_edge_row(r) for r in dropped),
        boosted=tuple(_edge_row(r) for r in boosted),
        without_pick_ids=tuple(sorted(pick_without)),
        with_pick_ids=tuple(sorted(pick_with)),
    )


# --------------------------------------------------------------------------- runner


def _print_rows(title: str, rows: Sequence[EdgeRow], top: int) -> None:
    print(f"\n{title} ({len(rows)}):")
    if not rows:
        print("  (none)")
        return
    for r in rows[:top]:
        flags = []
        if r.is_penalty_taker:
            flags.append("PEN")
        if r.is_set_piece_taker:
            flags.append("SP")
        flag_str = "+".join(flags) or "-"
        print(
            f"  {r.team_iso3} {r.display:<26} {r.position}  "
            f"E[g]={r.expected_goals:.3f}  EV={r.expected_points:.2f}  [{flag_str}]"
        )
    if len(rows) > top:
        print(f"  ... and {len(rows) - top} more")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=30, help="rows to print per section")
    parser.add_argument(
        "--group-matches", type=int, default=3, help="E[group matches] for the constant provider"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    players_csv = settings.static_dir / "players.csv"
    backup_csv = players_csv.with_suffix(".csv.bak")
    if not players_csv.exists():
        print(f"ERROR: {players_csv} not found", file=sys.stderr)
        return 1

    flagged = load_players(str(players_csv))
    if backup_csv.exists():
        baseline = load_players(str(backup_csv))
        # align baseline to the flagged roster (same ids); fall back to unflagging if ids drift
        base_ids = {p.player_id for p in baseline}
        if base_ids != {p.player_id for p in flagged}:
            print("NOTE: players.csv.bak roster differs from players.csv; "
                  "using flags-stripped players.csv as the baseline instead.")
            baseline = tuple(_unflag(p) for p in flagged)
        else:
            print(f"Baseline = {backup_csv.name} (pre-enrichment); flagged = {players_csv.name}.")
    else:
        print("No players.csv.bak found; baseline = players.csv with flags stripped.")
        baseline = tuple(_unflag(p) for p in flagged)

    n_pen = sum(1 for p in flagged if p.is_penalty_taker)
    n_setp = sum(1 for p in flagged if p.is_set_piece_taker)
    print(f"Flagged roster: {len(flagged)} players, {n_pen} penalty takers, {n_setp} set-piece takers.")

    ts_settings = TopscorersSettings(strict_provisional=False)
    rules = ScoringRules.from_yaml(settings.scoring_rules_path)

    metrics = load_setpiece_metrics()
    provider: EGoalsProvider = MeasuredEGoalsProvider(
        metrics, group_matches=args.group_matches, settings=ts_settings
    )
    print("E[goals]: MEASURED club per-90 rate from player_setpiece_metrics.csv (constant across runs).")

    diff = compute_flag_diff(
        flagged, baseline, rules, provider=provider, phase=Phase.GROUP, settings=ts_settings
    )

    print("\n" + "=" * 72)
    print("TOPSCORER DECISION DIFF — GROUP phase, E[goals] held constant (measured club rate)")
    print("=" * 72)
    print(f"Edge candidates: baseline={diff.baseline_edge_count}  flagged={diff.flagged_edge_count}")
    _print_rows("NEW edge candidates surfaced BY the flags (DEF/MID takers)", diff.new_edge, args.top)
    if diff.lost_edge:
        _print_rows("Edge LOST vs baseline (unexpected)", diff.lost_edge, args.top)
    _print_rows("Selected topscorers ADDED vs baseline", diff.selection_added, args.top)
    _print_rows("Selected topscorers DROPPED vs baseline", diff.selection_dropped, args.top)

    # the headline edge table (top flagged-edge by EV) for the human panel
    by_pos: dict[str, int] = {}
    for r in diff.flagged_edge:
        by_pos.setdefault(r.position, 0)
        by_pos[r.position] += 1
    print(f"\nFlagged-edge by position: {by_pos}")
    print(
        "\nNote: the SELECTED slate above is unchanged because that diff holds E[goals] CONSTANT — the "
        "edge flag alone is a CONTRARIAN DIAGNOSTIC. The SLATE-MOVING change is the penalty fold-in "
        "below, which ADDS E[goals] to no-market penalty takers."
    )

    # ---- the penalty E[goals] fold-in pick diff (now the slate SHOULD move) ----
    pt_csv = settings.static_dir / "penalty_takers.csv"
    print("\n" + "=" * 72)
    print("TOPSCORER PICK DIFF — GROUP phase, WITHOUT vs WITH the curated penalty E[goals] fold-in")
    print("=" * 72)
    if not pt_csv.exists():
        print(f"NOTE: {pt_csv.name} not found — run scripts/regen_national_takers.py first. Skipping.")
        return 0
    table = load_penalty_takers(pt_csv)
    n_pen_rows = sum(1 for recs in table.by_player.values() for r in recs if r.is_penalty)
    spg_map = _setpiece_goals_map(metrics)
    with_provider = PenaltyFoldinProvider(
        provider,
        table,
        n_phase_matches=args.group_matches,
        settings=ts_settings,
        setpiece_goals_by_id=spg_map,
    )
    foldin = compute_foldin_diff(
        flagged,
        rules,
        without_provider=provider,
        with_provider=with_provider,
        phase=Phase.GROUP,
        settings=ts_settings,
    )
    print(f"penalty_takers.csv penalty rows: {n_pen_rows}")
    print(f"players whose E[goals] the fold-in BOOSTED (no-market penalty takers): {len(foldin.boosted)}")
    _print_rows("Topscorers ADDED by the fold-in (no-market penalty takers entering the slate)",
                foldin.selection_added, args.top)
    _print_rows("Topscorers DROPPED (displaced by the fold-in)", foldin.selection_dropped, args.top)
    _print_rows("Boosted (E[goals] increased by the penalty fold-in)", foldin.boosted, args.top)
    print(
        "\nDouble-count suppression: a player with a market anytime-scorer price is NOT folded in "
        "(the line already prices the penalty; ADR-0011) — only MODEL-FALLBACK estimates gain E[goals]."
    )
    return 0


def _setpiece_goals_map(metrics: Mapping[str, Mapping[str, object]]) -> dict[str, float]:
    """player_id -> TRUSTED measured setpiece_goals (for the fold-in set-piece secondary)."""
    out: dict[str, float] = {}
    for pid, row in metrics.items():
        conf = _to_float(row.get("match_confidence"))
        spg = _to_float(row.get("setpiece_goals"))
        if conf is not None and conf >= TRUSTED_CONFIDENCE and spg is not None:
            out[pid] = spg
    return out


if __name__ == "__main__":
    sys.exit(main())
