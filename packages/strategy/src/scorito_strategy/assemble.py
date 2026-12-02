"""assemble.py — turn WP3/WP4/WP5 picks into one validated, frozen ``Entry``.

WP6 only *re-aggregates* the per-pick ``expected_points`` (already computed under the same
``ScoringRules`` by WP3/WP4/WP5) — it does NOT re-derive EV from grids (avoids two divergent EV
implementations; see WP6 spec §4). It also:

  - runs the provisional-rules gate on exactly the fields the GROUP entry depends on (R1/ADR-0005),
  - validates structural counts (72 group scorelines, the rules-required topscorer count, a champion),
  - computes ``expected_total_points`` = scorelines + standings_ev + topscorers + champion,
  - stamps ``scoring_rules_digest`` (a stable content hash of the active ScoringRules) and
    ``entry_hash`` (a deterministic sha256 of the canonical entry JSON, excluding ``entry_hash``).

``model_snapshot_ref`` may be re-stamped by WP8 ``reproduce.py`` on write; WP6 stamps a placeholder.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

import structlog
from scorito_contracts import (
    ChampionPick,
    Entry,
    FixtureDraw,
    Phase,
    RuleNotVerifiedError,
    ScorelinePick,
    ScoringRules,
    TopscorerPick,
)

from .errors import EntryAssemblyError, ProvisionalRulesError

log = structlog.get_logger(__name__)

# The exact scoring fields the GROUP entry's EV depends on (R1/ADR-0005). Standings + topscorer
# per-goal positions are included because their constants feed the components we sum.
GROUP_USED_RULE_PATHS: frozenset[str] = frozenset(
    {
        "match.GROUP.exact",
        "match.GROUP.toto",
        "stacking.exact_and_toto_stack",
        "standings.per_position",
        "topscorers.GROUP.count",
        "topscorers.GROUP.per_goal.GK",
        "topscorers.GROUP.per_goal.DEF",
        "topscorers.GROUP.per_goal.MID",
        "topscorers.GROUP.per_goal.ATT",
        "scoring_goals_only",
        "champion_bonus",
    }
)

# Group-phase entries have exactly 72 scorelines (12 groups x 6 matches in WK2026).
GROUP_SCORELINE_COUNT = 72


def used_rule_paths(phase: Phase) -> frozenset[str]:
    """The dotted scoring paths the entry's EV depends on for ``phase`` (R1 gate input)."""
    if phase is Phase.GROUP:
        return GROUP_USED_RULE_PATHS
    # Knockout-round entries are deferred (WP6 spec §1); mirror the same per-phase fields.
    pfx = phase.value
    return frozenset(
        {
            f"match.{pfx}.exact",
            f"match.{pfx}.toto",
            "stacking.exact_and_toto_stack",
            f"topscorers.{pfx}.count",
            f"topscorers.{pfx}.per_goal.GK",
            f"topscorers.{pfx}.per_goal.DEF",
            f"topscorers.{pfx}.per_goal.MID",
            f"topscorers.{pfx}.per_goal.ATT",
            "scoring_goals_only",
            "champion_bonus",
        }
    )


def scoring_rules_digest(rules: ScoringRules) -> str:
    """A stable content hash of the active ScoringRules (provenance for the Entry).

    Deterministic across runs: dumps the frozen model with sorted keys (pydantic emits enum keys as
    their values) and hashes the canonical JSON. Two rule sets that score identically hash identically.
    """
    payload = rules.model_dump(mode="json")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_entry_hash(entry: Entry) -> str:
    """Deterministic sha256 over the canonical entry CONTENT.

    Excludes ``entry_hash`` itself plus the run-metadata fields ``created_utc`` (wall-clock) and
    ``model_snapshot_ref`` (set at snapshot time), so two runs on the SAME inputs + scoring rules
    produce an IDENTICAL hash (WP8 reproducibility AC). Changing any pick/aggregate changes the hash.
    """
    payload = entry.model_dump(mode="json")
    for meta_field in ("entry_hash", "created_utc", "model_snapshot_ref"):
        payload.pop(meta_field, None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _gate(phase: Phase, rules: ScoringRules, *, strict: bool) -> None:
    """Run the provisional-rules gate; raise (strict) or warn (non-strict). No silent failure."""
    used = set(used_rule_paths(phase))
    try:
        provisional = rules.assert_verified(used=used, strict=strict)
    except RuleNotVerifiedError as e:
        raise ProvisionalRulesError(e.provisional_paths) from e
    if provisional:
        log.warning(
            "strategy.provisional_rules",
            provisional_paths=provisional,
            strict=strict,
            action="proceeding (non-strict)",
        )


def _validate_structure(
    phase: Phase,
    scorelines: list[ScorelinePick],
    topscorers: list[TopscorerPick],
    champion: ChampionPick | None,
    rules: ScoringRules,
    fixtures: FixtureDraw,
) -> None:
    """Structural validation — no silent under-fill (WP6 AC1)."""
    n_phase_matches = sum(1 for m in fixtures.matches if m.phase is phase)
    if phase is Phase.GROUP:
        if len(scorelines) != GROUP_SCORELINE_COUNT:
            raise EntryAssemblyError(
                f"GROUP entry needs exactly {GROUP_SCORELINE_COUNT} scorelines, got {len(scorelines)}."
            )
    elif n_phase_matches and len(scorelines) != n_phase_matches:
        # Knockout: exactly one scoreline per fixture in the round (no silent under-fill).
        raise EntryAssemblyError(
            f"{phase.value} entry needs exactly {n_phase_matches} scorelines "
            f"(one per fixture), got {len(scorelines)}."
        )

    expected_ts = rules.topscorer_count(phase)
    if len(topscorers) != expected_ts:
        raise EntryAssemblyError(
            f"{phase.value} entry needs exactly {expected_ts} topscorers "
            f"(rules.topscorer_count), got {len(topscorers)}."
        )

    # The champion is chosen + locked at the GROUP deadline; knockout-round entries carry it forward
    # (champion=None) and never re-pick or re-score it (the 250 bonus is a one-time tournament award).
    if phase is Phase.GROUP and champion is None:
        raise EntryAssemblyError(f"{phase.value} entry requires a champion pick (got None).")

    # No duplicate match picks, and every pick must reference a known match for this phase.
    seen: set[str] = set()
    for s in scorelines:
        if s.match_id in seen:
            raise EntryAssemblyError(f"Duplicate scoreline for match_id {s.match_id!r}.")
        seen.add(s.match_id)
    known = {m.match_id for m in fixtures.matches if m.phase is phase}
    if known:  # only enforce membership when the FixtureDraw carries this phase's matches
        unknown = sorted(s.match_id for s in scorelines if s.match_id not in known)
        if unknown:
            raise EntryAssemblyError(
                f"{len(unknown)} scoreline(s) reference matches not in the FixtureDraw "
                f"for phase {phase.value}: {unknown[:5]}{'...' if len(unknown) > 5 else ''}."
            )

    # Every topscorer pick must carry the entry's phase.
    bad_phase = [t.player.display for t in topscorers if t.phase is not phase]
    if bad_phase:
        raise EntryAssemblyError(
            f"Topscorer picks carry the wrong phase (expected {phase.value}): {bad_phase}."
        )


def expected_total_points(
    scorelines: list[ScorelinePick],
    topscorers: list[TopscorerPick],
    champion: ChampionPick | None,
    *,
    standings_ev: float = 0.0,
) -> float:
    """Sum the four EV components: scorelines + standings_ev + topscorers + champion."""
    total = sum(s.expected_points for s in scorelines)
    total += standings_ev or 0.0
    total += sum(t.expected_points for t in topscorers)
    total += champion.expected_points if champion is not None else 0.0
    return total


def assemble_entry(
    phase: Phase,
    scorelines: list[ScorelinePick],
    topscorers: list[TopscorerPick],
    champion: ChampionPick | None,
    rules: ScoringRules,
    *,
    objective: str = "ev_points",
    fixtures: FixtureDraw,
    standings_ev: float | None = None,
    p_win_estimate: float | None = None,
    strict_rules: bool = True,
    model_snapshot_ref: str = "",
    created_utc: datetime | None = None,
) -> Entry:
    """Assemble a validated, frozen :class:`~scorito_contracts.Entry`.

    Validates the provisional-rules gate + structural counts, computes ``expected_total_points``,
    and stamps the rules digest and a deterministic ``entry_hash``. Raises a typed error on any
    structural violation (no silent under-fill).
    """
    _gate(phase, rules, strict=strict_rules)
    _validate_structure(phase, scorelines, topscorers, champion, rules, fixtures)

    total = expected_total_points(scorelines, topscorers, champion, standings_ev=standings_ev or 0.0)

    base = Entry(
        created_utc=created_utc or datetime.now(UTC),
        phase=phase,
        scorelines=tuple(scorelines),
        topscorers=tuple(topscorers),
        champion=champion,
        objective=objective,
        scoring_rules_digest=scoring_rules_digest(rules),
        expected_total_points=total,
        p_win_estimate=p_win_estimate,
        entry_hash="",
        model_snapshot_ref=model_snapshot_ref,
    )
    # Stamp the deterministic hash last (over everything except entry_hash itself).
    entry = base.model_copy(update={"entry_hash": compute_entry_hash(base)})
    log.info(
        "strategy.entry_assembled",
        phase=phase.value,
        objective=objective,
        scorelines=len(scorelines),
        topscorers=len(topscorers),
        expected_total_points=round(total, 3),
        entry_hash=entry.entry_hash,
    )
    return entry
