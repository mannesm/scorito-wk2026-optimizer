"""EV-recovery: validating the ADDITIVE DECOMPOSITION (ADR-0012 §"central mathematical fact", WP9 AC1).

ADR-0012's load-bearing claim is that ``S(e, ω)`` is ADDITIVE across the four scoring categories, so by
linearity of expectation ``E_ω[S(e, ω)]`` decomposes into the per-category expected points — and the global
EV-argmax is exactly the component-wise argmax the pipeline already ships. This module checks exactly that
decomposition: that the per-category means sum to the joint mean.

SCOPE / HONESTY: this is NOT a scorer-correctness check — it is a decomposition (linearity-of-expectation)
check. The "marginal path" (:func:`per_category_means`) reuses the SAME private scoring kernels
(``_match_points_for_entry`` / ``_topscorer_points_for_entry`` / ``_champion_points_for_entry`` / the same
standings logic / the same ``player_goals_cache``) as the joint path, so ``mean_k(Σ_c X_c[k]) ==
Σ_c mean_k(X_c[k])`` holds by linearity REGARDLESS of whether those kernels are correct (``abs_diff == 0``
proves only the additive split, not the per-category arithmetic). SCORER CORRECTNESS is pinned INDEPENDENTLY
in ``tests/test_universe_scorer.py`` (hand-computed expected totals for all four categories + orientation).

Two computations of the same expectation that must agree by linearity:

1. ``mean(score_entry_over_sample(...))``  — the JOINT path (score each universe, then average).
2. ``additive_expected_points_from_sample(...)`` — the MARGINAL path (average each category's per-universe
   contribution SEPARATELY, then sum). Given the SAME ``player_goals_cache`` for both, (1) == (2) EXACTLY
   (to float-accumulation noise), because both are means of the same per-universe components summed in a
   different order. The per-category breakdown is also a useful diagnostic (the verified EV separation
   profile match >> standings >> topscorer >> champion).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scorito_contracts import ScoringRules
from scorito_scorelines import predicted_table
from scorito_tournament import RichUniverse

from .errors import MissingGroupTeamsError
from .types import EntryCandidate
from .universe_scorer import (
    _champion_points_for_entry,
    _match_points_for_entry,
    _result_index,
    _topscorer_points_for_entry,
    score_entry_over_sample,
)


def per_category_means(
    entry: EntryCandidate,
    universes: Sequence[RichUniverse],
    rules: ScoringRules,
    *,
    fixture_orientation: Mapping[str, tuple[str, str]],
    group_of_match: Mapping[str, str],
    group_teams: Mapping[str, tuple[str, ...]],
    player_goals_cache: Sequence[Mapping[str, int]],
    tiebreakers: Sequence[str] | None = None,
    fifa_rank: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """Empirical per-category EXPECTED points, each averaged over the sample (the MARGINAL path).

    * ``match``     : mean over universes of the entry's total match points (empirical scoreline dist).
    * ``standings`` : mean over universes of standings points = per_position × empirical hit-rate, capped.
    * ``topscorer`` : mean over universes of the picked topscorers' realized-goal points (share-based).
    * ``champion``  : champion_bonus × empirical p_champion-hit.

    Computing each category's mean SEPARATELY and summing them is the additive decomposition; it must equal
    the mean of the per-universe totals (the joint path). Returns the four means + their sum.
    """
    tb = tuple(tiebreakers) if tiebreakers is not None else tuple(rules.standings_tiebreakers)
    n = len(universes)
    if n == 0:
        raise ValueError("per_category_means: empty universe sample.")

    match_vals = np.empty(n)
    standings_vals = np.empty(n)
    topscorer_vals = np.empty(n)
    champion_vals = np.empty(n)

    per_pos = rules.standings_per_position.value
    cap = float(rules.standings_max_per_group)

    # Pre-group our picks once (entry is fixed across universes).
    outcome_by_group: dict[str, dict[tuple[str, str], tuple[int, int]]] = {}
    for match_id, pick in entry.scorelines.items():
        group = group_of_match.get(match_id)
        if group is None:
            continue
        orient = fixture_orientation[match_id]
        outcome_by_group.setdefault(group, {})[orient] = pick
    # No silent team-list fallback: require group_teams for every group whose standings we score
    # (mirrors universe_scorer._standings_points_for_entry exactly so the abs_diff==0 invariant holds).
    predicted_by_group: dict[str, list[str]] = {}
    for group, outcome in outcome_by_group.items():
        if group not in group_teams:
            raise MissingGroupTeamsError(
                f"group_teams is missing scored group {group!r}; cannot build its predicted table "
                "(no silent team-list fallback)."
            )
        predicted_by_group[group] = predicted_table(
            list(group_teams[group]), outcome, tb, fifa_rank=fifa_rank
        )

    for k, u in enumerate(universes):
        result_index = _result_index(u.group_results)
        match_vals[k] = _match_points_for_entry(entry, fixture_orientation, result_index, rules)

        s_total = 0.0
        for group, predicted in predicted_by_group.items():
            realized_order = u.group_tables.get(group)
            if not realized_order:
                continue
            realized_pos = {team: pos for pos, team in enumerate(realized_order)}
            hits = sum(1 for pos, team in enumerate(predicted) if realized_pos.get(team) == pos)
            s_total += min(per_pos * hits, cap)
        standings_vals[k] = s_total

        topscorer_vals[k] = _topscorer_points_for_entry(entry, player_goals_cache[k], rules)
        champion_vals[k] = _champion_points_for_entry(entry, u, rules)

    return {
        "match": float(np.mean(match_vals)),
        "standings": float(np.mean(standings_vals)),
        "topscorer": float(np.mean(topscorer_vals)),
        "champion": float(np.mean(champion_vals)),
        "total": float(
            np.mean(match_vals) + np.mean(standings_vals) + np.mean(topscorer_vals) + np.mean(champion_vals)
        ),
    }


def additive_expected_points_from_sample(
    entry: EntryCandidate,
    universes: Sequence[RichUniverse],
    rules: ScoringRules,
    *,
    fixture_orientation: Mapping[str, tuple[str, str]],
    group_of_match: Mapping[str, str],
    group_teams: Mapping[str, tuple[str, ...]],
    player_goals_cache: Sequence[Mapping[str, int]],
    tiebreakers: Sequence[str] | None = None,
    fifa_rank: Mapping[str, int] | None = None,
) -> float:
    """The additive (marginal-path) expected points: sum of the four per-category means."""
    return per_category_means(
        entry,
        universes,
        rules,
        fixture_orientation=fixture_orientation,
        group_of_match=group_of_match,
        group_teams=group_teams,
        player_goals_cache=player_goals_cache,
        tiebreakers=tiebreakers,
        fifa_rank=fifa_rank,
    )["total"]


def ev_recovery_report(
    entry: EntryCandidate,
    universes: Sequence[RichUniverse],
    rules: ScoringRules,
    *,
    fixture_orientation: Mapping[str, tuple[str, str]],
    group_of_match: Mapping[str, str],
    group_teams: Mapping[str, tuple[str, ...]],
    team_shares: Mapping[str, Mapping[str, float]],
    player_goals_cache: Sequence[Mapping[str, int]],
    seed: int,
    crn: bool = True,
    tiebreakers: Sequence[str] | None = None,
    fifa_rank: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """Compare the JOINT mean (score each universe, average) to the MARGINAL sum (the decomposition).

    Returns ``joint_mean``, ``joint_se``, the four ``per_category`` means + their ``additive_total``, and
    the ``abs_diff`` between joint and additive. With the SAME ``player_goals_cache`` for both paths the
    two means are arithmetically identical (``abs_diff`` ~ float noise) — this validates the ADDITIVE
    DECOMPOSITION (linearity of expectation: per-category means sum to the joint mean), NOT scorer
    correctness (both paths share the same kernels, so equality holds regardless of their arithmetic).
    SCORER correctness is pinned independently in ``tests/test_universe_scorer.py``.
    """
    s_e = score_entry_over_sample(
        entry,
        universes,
        rules,
        fixture_orientation=fixture_orientation,
        group_of_match=group_of_match,
        group_teams=group_teams,
        team_shares=team_shares,
        seed=seed,
        crn=crn,
        tiebreakers=tiebreakers,
        fifa_rank=fifa_rank,
        player_goals_cache=player_goals_cache,
    )
    cats = per_category_means(
        entry,
        universes,
        rules,
        fixture_orientation=fixture_orientation,
        group_of_match=group_of_match,
        group_teams=group_teams,
        player_goals_cache=player_goals_cache,
        tiebreakers=tiebreakers,
        fifa_rank=fifa_rank,
    )
    joint_mean = float(np.mean(s_e))
    joint_se = float(np.std(s_e, ddof=1) / np.sqrt(len(s_e))) if len(s_e) > 1 else 0.0
    return {
        "joint_mean": joint_mean,
        "joint_se": joint_se,
        "match": cats["match"],
        "standings": cats["standings"],
        "topscorer": cats["topscorer"],
        "champion": cats["champion"],
        "additive_total": cats["total"],
        "abs_diff": abs(joint_mean - cats["total"]),
    }
