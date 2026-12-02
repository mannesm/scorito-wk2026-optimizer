"""Coordinate-ascent local search over the decision variables (ADR-0012 §4 / WP9 §4).

Generalizes ``scorelines.couple_group``'s accept-iff-improves shape from ``Σ match EV + standings_ev`` to an
ARBITRARY functional ``J`` over the CRN-shared universe sample. Warm-started from the EV entry (``entry0``),
the search tries swapping each decision variable to one of its candidates and accepts a move IFF ``J``
improves by MORE than the SE of the CRN-PAIRED difference (so sampling noise can never drive a move — the
property CRN buys us). Decision variables: per-match scoreline (its top-k EV candidates), topscorer swaps,
champion swaps. Bounded iterations + a leverage clamp (max fraction of variables flipped off the warm start).

With ``objective="ev"`` and/or no field the search REPRODUCES ``entry0`` (a fixed point — there is no move
that strictly improves the additive optimum; AC: the EV entry is unchanged). With a field + ``p_win``/
``e_prize`` it deviates only where the field + tail justify a move beyond the SE.

The per-universe objective CONTRIBUTION (averaged to J) is what we pair across candidates for the SE:
* ``ev``      -> the score itself (S_e[k]).
* ``p_win``   -> the strict-win indicator 1[S_e[k] > max_j F[:,k]].
* ``e_prize`` -> the per-universe payout under the PrizeTable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import numpy as np
import structlog
from scorito_contracts import Entry, ScorelinePick, ScoringRules
from scorito_tournament import RichUniverse

from .config import JointOptSettings, get_jointopt_settings
from .errors import FieldRequiredError, OptimizerError
from .objective_fn import _field_max, evaluate_objective
from .types import R6_DISCLAIMER, EntryCandidate, FieldSimReport, MetricSE, PrizeTable
from .universe_scorer import score_entry_over_sample

log = structlog.get_logger(__name__)


# --------------------------------------------------------------------------- per-universe contributions


def _per_universe_contribution(
    s_e: np.ndarray, field: np.ndarray | None, objective: str, prize_table: PrizeTable | None
) -> np.ndarray:
    """The per-universe value whose MEAN is J (for the CRN-paired move-acceptance SE)."""
    if objective == "ev":
        return s_e
    if field is None or field.size == 0:
        raise FieldRequiredError(
            f"objective {objective!r} is undefined without a field of opponents; none supplied "
            "(p_win/e_prize never silently fall back to EV)."
        )
    if objective == "p_win":
        return (s_e > _field_max(field)).astype(float)
    if objective == "e_prize":
        if prize_table is None:
            raise OptimizerError("e_prize requires a PrizeTable.")
        s = s_e[None, :]
        strictly_above = (field > s).sum(axis=0)
        equal = (field == s).sum(axis=0)
        best_rank = 1 + strictly_above
        n_tied = 1 + equal
        return np.array(
            [prize_table.payout_for_block(int(best_rank[k]), int(n_tied[k])) for k in range(s_e.shape[0])],
            dtype=float,
        )
    raise OptimizerError(f"Unknown objective {objective!r}.")


def _paired_diff_se(contrib_new: np.ndarray, contrib_cur: np.ndarray) -> float:
    """SE of the mean of the CRN-PAIRED difference ``contrib_new - contrib_cur`` (variance reduction)."""
    diff = contrib_new - contrib_cur
    n = diff.shape[0]
    if n <= 1:
        return 0.0
    return float(np.std(diff, ddof=1) / np.sqrt(n))


def _max_flips_from_cap(leverage_cap: float, n_vars: int) -> int | None:
    """Translate a fractional ``leverage_cap`` into the DISTINCT-flip clamp (the tristate the search reads).

    The clamp is a tristate so "zero deviation" is never confused with "no clamp":

    * ``leverage_cap <= 0.0``  -> ``0``    — ZERO deviation: reject every move, return ``entry0`` unchanged.
    * ``leverage_cap >= 1.0``  -> ``None`` — NO clamp: every variable may flip (unbounded deviation).
    * ``0 < leverage_cap < 1`` -> ``max(1, round(cap·n_vars))`` — at most that many distinct flips. The
      floor of 1 guarantees a POSITIVE cap always permits at least one move (a small ``n_vars`` rounding
      to 0 must NOT silently become "no moves" — that trap is exactly what ``leverage_cap=0.0`` is for).
    """
    if leverage_cap <= 0.0:
        return 0
    if leverage_cap >= 1.0:
        return None
    return max(1, int(round(leverage_cap * n_vars)))


def _distinct_flips(candidate: EntryCandidate, entry0: EntryCandidate) -> int:
    """Number of DISTINCT decision variables changed in ``candidate`` vs the ``entry0`` warm start.

    Counts each changed variable ONCE regardless of how many coordinate-ascent passes touched it: each
    differing match scoreline (+1), the champion if changed (+1), the topscorer slate if changed (+1).
    This is what the leverage clamp bounds and what ``leverage_notes`` reports (distinct variables off EV).
    """
    flips = sum(
        1 for mid, pick in candidate.scorelines.items() if entry0.scorelines.get(mid) != pick
    )
    if candidate.champion != entry0.champion:
        flips += 1
    if candidate.topscorers != entry0.topscorers:
        flips += 1
    return flips


class JointOptimizer:
    """The package's single optimization entry point (ADR-0012 §"Integration path")."""

    def __init__(self, settings: JointOptSettings | None = None) -> None:
        self.settings = settings or get_jointopt_settings()

    def optimize(
        self,
        entry0: EntryCandidate,
        *,
        universes: Sequence[RichUniverse],
        field_scores: np.ndarray | None,
        rules: ScoringRules,
        objective: str,
        candidates_by_match: Mapping[str, Sequence[tuple[int, int]]],
        fixture_orientation: Mapping[str, tuple[str, str]],
        group_of_match: Mapping[str, str],
        group_teams: Mapping[str, tuple[str, ...]],
        team_shares: Mapping[str, Mapping[str, float]],
        player_goals_cache: Sequence[Mapping[str, int]],
        champion_candidates: Sequence[object] = (),
        topscorer_candidates: Sequence[object] = (),
        prize_table: PrizeTable | None = None,
        tiebreakers: Sequence[str] | None = None,
        fifa_rank: Mapping[str, int] | None = None,
    ) -> tuple[EntryCandidate, FieldSimReport]:
        """Local-search ``entry0`` to maximize ``J`` on the CRN-shared universe sample.

        ``field_scores`` is the ``n_opp × N`` field matrix on the SAME universes (None only for ``ev``).
        ``candidates_by_match[match_id]`` is the top-k EV scoreline candidates the search may swap to.
        ``champion_candidates`` / ``topscorer_candidates`` are alternative ``ChampionPick`` / topscorer
        slates (each a ``tuple[TopscorerPick, ...]``) for those swaps. Returns the optimized candidate +
        a :class:`FieldSimReport`. With ``objective="ev"`` / no field this is a fixed point on the picks.
        """
        if not universes:
            raise OptimizerError("optimize: empty universe sample.")
        n = len(universes)
        if field_scores is not None and field_scores.size and field_scores.shape[1] != n:
            raise OptimizerError(
                f"field_scores has {field_scores.shape[1]} universes; expected {n}."
            )

        def score(candidate: EntryCandidate) -> np.ndarray:
            return score_entry_over_sample(
                candidate,
                universes,
                rules,
                fixture_orientation=fixture_orientation,
                group_of_match=group_of_match,
                group_teams=group_teams,
                team_shares=team_shares,
                seed=self.settings.seed,
                crn=self.settings.crn,
                tiebreakers=tiebreakers,
                fifa_rank=fifa_rank,
                player_goals_cache=player_goals_cache,
            )

        def contrib(candidate: EntryCandidate) -> np.ndarray:
            return _per_universe_contribution(score(candidate), field_scores, objective, prize_table)

        cur = entry0
        cur_contrib = contrib(cur)
        cur_j = float(np.mean(cur_contrib))

        # Leverage clamp: cap the number of DISTINCT decision variables changed off the warm start.
        # (Re-touching the same variable across coordinate-ascent passes is ONE flip, not many.)
        #
        # ``max_flips`` is a TRISTATE — distinguishing "zero deviation" from "no clamp" (the old
        # ``if max_flips and ...`` collapsed both onto the same falsy branch, so leverage_cap=0.0 silently
        # ran UNBOUNDED instead of pinning to entry0):
        #   * ``None``         -> NO clamp (unbounded deviation; leverage_cap >= 1.0).
        #   * integer ``>= 0`` -> at most that many DISTINCT flips; ``0`` means ZERO deviation (no moves).
        n_vars = len(entry0.scorelines) + (1 if self.settings.optimize_champion else 0) + (
            1 if self.settings.optimize_topscorers else 0
        )
        max_flips = _max_flips_from_cap(self.settings.leverage_cap(), n_vars)
        notes: list[str] = []
        if max_flips == 0:
            # leverage_cap == 0.0 -> ZERO deviation: every move is rejected, entry0 is returned unchanged.
            notes.append("leverage_cap=0.0: zero deviation (entry pinned to the EV warm start).")

        accept_thresh = self.settings.accept_se_multiple

        def try_move(trial: EntryCandidate) -> bool:
            nonlocal cur, cur_contrib, cur_j
            # A move is allowed only if, after it, the count of DISTINCT changed variables vs entry0 stays
            # within the clamp (so a move that would push us past the cap is rejected — never silently).
            # ``max_flips is None`` == no clamp; ``max_flips == 0`` rejects every move (zero deviation).
            if max_flips is not None and _distinct_flips(trial, entry0) > max_flips:
                return False
            trial_contrib = contrib(trial)
            trial_j = float(np.mean(trial_contrib))
            se = _paired_diff_se(trial_contrib, cur_contrib)
            if trial_j > cur_j + accept_thresh * se and trial_j > cur_j:
                cur, cur_contrib, cur_j = trial, trial_contrib, trial_j
                return True
            return False

        for _ in range(self.settings.local_search_iters):
            improved = False
            if self.settings.optimize_scorelines:
                for match_id, cands in candidates_by_match.items():
                    for cand in cands:
                        if cand == cur.scorelines.get(match_id):
                            continue
                        if try_move(cur.with_scoreline(match_id, cand)):
                            improved = True
            if self.settings.optimize_champion and champion_candidates:
                for champ in champion_candidates:
                    if champ == cur.champion:
                        continue
                    if try_move(cur.with_champion(champ)):  # type: ignore[arg-type]
                        improved = True
            if self.settings.optimize_topscorers and topscorer_candidates:
                for slate in topscorer_candidates:
                    if tuple(slate) == cur.topscorers:  # type: ignore[arg-type]
                        continue
                    if try_move(cur.with_topscorers(tuple(slate))):  # type: ignore[arg-type]
                        improved = True
            if not improved:
                break

        flips = _distinct_flips(cur, entry0)
        final_scores = score(cur)
        report = _build_report(
            final_scores,
            field_scores,
            objective,
            prize_table,
            n_universes=n,
            notes=notes,
            flips=flips,
        )
        log.info(
            "jointopt.optimize_done",
            objective=objective,
            j_value=round(report_objective_value(report, objective), 6),
            flips=flips,
            max_flips=max_flips,
            n_universes=n,
        )
        return cur, report


def _build_report(
    s_e: np.ndarray,
    field_scores: np.ndarray | None,
    objective: str,
    prize_table: PrizeTable | None,
    *,
    n_universes: int,
    notes: list[str],
    flips: int,
) -> FieldSimReport:
    """Assemble the FieldSimReport (p_win / expected_rank / expected_prize + SE) from a final score vector."""
    from .objective_fn import expected_rank, j_e_prize, j_p_win

    mc_se: dict[str, float] = {}
    leverage_notes = list(notes)
    leverage_notes.append(f"variables flipped off the EV warm start: {flips}")

    if field_scores is None or field_scores.size == 0:
        # EV-only: p_win/expected_rank/expected_prize are undefined; report 0 with a note.
        ev_metric: MetricSE = evaluate_objective("ev", s_e)
        mc_se["ev"] = ev_metric.se
        leverage_notes.append(
            "no field supplied: p_win/expected_rank/expected_prize are undefined (EV mode)."
        )
        return FieldSimReport(
            p_win=0.0,
            expected_rank=0.0,
            expected_prize=0.0,
            mc_se=mc_se,
            leverage_notes=tuple(leverage_notes),
            disclaimer=R6_DISCLAIMER,
            objective=objective,
            n_universes=n_universes,
            n_opponents=0,
        )

    pwin = j_p_win(s_e, field_scores)
    erank = expected_rank(s_e, field_scores)
    eprize = (
        j_e_prize(s_e, field_scores, prize_table)
        if prize_table is not None
        else MetricSE(value=0.0, se=0.0)
    )
    mc_se["p_win"] = pwin.se
    mc_se["expected_rank"] = erank.se
    if prize_table is not None:
        mc_se["expected_prize"] = eprize.se
    return FieldSimReport(
        p_win=pwin.value,
        expected_rank=erank.value,
        expected_prize=eprize.value,
        mc_se=mc_se,
        leverage_notes=tuple(leverage_notes),
        disclaimer=R6_DISCLAIMER,
        objective=objective,
        n_universes=n_universes,
        n_opponents=int(field_scores.shape[0]),
    )


def report_objective_value(report: FieldSimReport, objective: str) -> float:
    """The headline J value carried by a report (for logging)."""
    if objective == "p_win":
        return report.p_win
    if objective == "e_prize":
        return report.expected_prize
    return 0.0


# --------------------------------------------------------------------------- candidate <-> Entry


def candidate_to_entry(
    candidate: EntryCandidate,
    *,
    rules: ScoringRules,
    objective: str,
    expected_total_points: float = 0.0,
    p_win_estimate: float | None = None,
    ownership_estimate: float | None = None,
    created_utc: datetime | None = None,
    ev_by_match: Mapping[str, float] | None = None,
) -> Entry:
    """Materialize an :class:`EntryCandidate` back into a full contract ``Entry`` (loss-free re-assembly).

    ``ev_by_match[match_id]`` optionally supplies the per-match expected points to stamp on each
    ``ScorelinePick`` (else 0). ``ownership_estimate`` populates ``ChampionPick.ownership_estimate`` (the
    field's champion pick-share). This is the bridge to ``StrategyService.build_entry(..., field_sim=...)``.
    """
    scorelines = tuple(
        ScorelinePick(
            match_id=mid,
            home_goals=h,
            away_goals=a,
            expected_points=float((ev_by_match or {}).get(mid, 0.0)),
        )
        for mid, (h, a) in candidate.scorelines.items()
    )
    champ = candidate.champion
    if ownership_estimate is not None:
        champ = champ.model_copy(update={"ownership_estimate": ownership_estimate})
    return Entry(
        created_utc=created_utc or datetime.now(UTC),
        phase=candidate.phase,
        scorelines=scorelines,
        topscorers=candidate.topscorers,
        champion=champ,
        objective=objective,
        expected_total_points=expected_total_points,
        p_win_estimate=p_win_estimate,
    )
