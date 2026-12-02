"""Internal WP9 types — all package-LOCAL (never added to scorito_contracts).

The cross-package surfaces stay the existing contracts (``Entry`` / ``ScorelinePick`` / ``TopscorerPick``
/ ``ChampionPick``). WP9 introduces three local concepts:

* :class:`EntryCandidate` — the optimizer's working representation of a full set of decision variables
  (72 group scorelines + topscorer slate + champion). It is a thin, hashable projection of an ``Entry``
  to/from which it converts; the optimizer mutates *candidates*, not frozen ``Entry`` objects.
* :class:`FieldSimReport` — the opaque ``field_sim`` object handed to ``StrategyService.build_entry``. It
  exposes ``.p_win`` (READ by the existing ``PWinObjective`` via ``getattr(field_sim, "p_win")``) plus
  ``expected_rank`` / ``expected_prize`` / ``mc_se`` / ``leverage_notes`` / ``disclaimer`` / ``objective``.
* :class:`PrizeTable` — a parametrized tiered payout + tie-split for the ``e_prize`` functional (the real
  Scorito national tiers are unknown — DISPUTED — so this is documented and configurable, ADR-0012 §OPEN).

:class:`MetricSE` carries a value alongside its Monte-Carlo standard error so no contrarian number ever
ships without its band (LOCKED, ADR-0012 / R6).
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field
from scorito_contracts import (
    ChampionPick,
    Entry,
    Phase,
    TopscorerPick,
)

# The R6 disclaimer string stamped on every FieldSimReport. The field is an unmeasured proxy and one
# tournament is one sample, so P(win) / E[prize] are DIRECTIONAL, never validated win probabilities.
R6_DISCLAIMER: str = (
    "DIRECTIONAL ONLY (R6): the field is an unmeasured market-derived proxy and one tournament is one "
    "sample. p_win / expected_prize are NOT validated win probabilities; read with their mc_se band."
)


class MetricSE(BaseModel):
    """A scalar metric estimate with its Monte-Carlo standard error (the +/- band)."""

    model_config = ConfigDict(frozen=True)

    value: float
    se: float  # standard error of the Monte-Carlo estimate over the N-universe sample


class EntryCandidate(BaseModel):
    """The optimizer's working set of decision variables for one entry.

    A *projection* of an ``Entry``: the group scorelines as ``match_id -> (home_goals, away_goals)``, the
    topscorer picks, and the champion pick (carrying the existing ``TopscorerPick`` / ``ChampionPick``
    contracts verbatim so re-assembly is loss-free). The optimizer swaps entries here, then converts back
    to a full ``Entry`` via :func:`scorito_jointopt.optimize.candidate_to_entry` for the strategy hand-off.

    ``scorelines`` keys are match_ids; values are the predicted ``(home, away)`` goals in the FIXTURE's
    home/away orientation (the universe scorer re-orients to the realized result). Frozen for safety; the
    optimizer builds NEW candidates via :meth:`with_scoreline` / :meth:`with_topscorers` /
    :meth:`with_champion`.
    """

    model_config = ConfigDict(frozen=True)

    phase: Phase
    # match_id -> (home_goals, away_goals) in the fixture's orientation
    scorelines: dict[str, tuple[int, int]]
    topscorers: tuple[TopscorerPick, ...]
    champion: ChampionPick

    @classmethod
    def from_entry(cls, entry: Entry) -> EntryCandidate:
        """Project a full ``Entry`` to the optimizer's decision-variable view."""
        if entry.champion is None:
            raise ValueError("EntryCandidate requires a champion pick; entry.champion is None.")
        scorelines = {s.match_id: (s.home_goals, s.away_goals) for s in entry.scorelines}
        return cls(
            phase=entry.phase,
            scorelines=scorelines,
            topscorers=tuple(entry.topscorers),
            champion=entry.champion,
        )

    def with_scoreline(self, match_id: str, pick: tuple[int, int]) -> EntryCandidate:
        new = dict(self.scorelines)
        new[match_id] = pick
        return self.model_copy(update={"scorelines": new})

    def with_topscorers(self, topscorers: tuple[TopscorerPick, ...]) -> EntryCandidate:
        return self.model_copy(update={"topscorers": topscorers})

    def with_champion(self, champion: ChampionPick) -> EntryCandidate:
        return self.model_copy(update={"champion": champion})


class FieldSimReport(BaseModel):
    """The opaque ``field_sim`` object the strategy layer reads unchanged.

    ``StrategyService.build_entry(..., field_sim=report)`` routes this to ``ObjectiveContext.field_sim``,
    and the existing ``PWinObjective`` / ``ExpectedRankObjective`` read ``getattr(field_sim, "p_win")``.
    Every contrarian number carries its Monte-Carlo SE (``mc_se``) and the R6 disclaimer (LOCKED).

    Plain pydantic model (NOT frozen) so it is a duck-typed ``.p_win`` carrier exactly as the strategy
    hook expects; it is a derived report, never re-fed into the optimizer.
    """

    model_config = ConfigDict()

    p_win: float
    expected_rank: float
    expected_prize: float
    mc_se: dict[str, float] = Field(default_factory=dict)
    leverage_notes: tuple[str, ...] = ()
    disclaimer: str = R6_DISCLAIMER
    objective: str = "p_win"
    n_universes: int = 0
    n_opponents: int = 0


class PrizeTable(BaseModel):
    """Parametrized tiered payout + tie-split for the ``e_prize`` functional.

    ``tiers`` is ``((rank_threshold, payout), ...)`` sorted ascending by ``rank_threshold`` (1-based,
    inclusive): an entry finishing at integer rank ``r`` earns the payout of the FIRST tier whose
    threshold ``>= r`` (so ``((1, 1000.0), (10, 100.0))`` pays 1000 for rank 1 and 100 for ranks 2..10).
    Ranks past the last threshold earn ``payout_outside`` (default 0).

    Tie handling (``tie_split``):

    * ``"split"`` (default) — entries sharing a rank block split the SUM of the payouts that block's
      ranks would have earned, equally (the standard pool tie-split). E.g. two entries tied for rank 1
      under ``((1, 1000.0), (3, 200.0))`` each get ``(1000 + 200) / 2``.
    * ``"first"`` — every tied entry receives the payout of the block's BEST (lowest) rank (optimistic).

    Real Scorito national tiers are UNKNOWN (DISPUTED, ADR-0012 §OPEN); this is documented + configurable.
    """

    model_config = ConfigDict(frozen=True)

    tiers: tuple[tuple[int, float], ...]
    payout_outside: float = 0.0
    tie_split: str = "split"

    def payout_for_rank(self, rank: int) -> float:
        """Payout for a single (untied) 1-based ``rank`` under the tier ladder."""
        for threshold, payout in self.tiers:
            if rank <= threshold:
                return payout
        return self.payout_outside

    def payout_for_block(self, best_rank: int, n_tied: int) -> float:
        """Per-entry payout for ``n_tied`` entries sharing ranks ``best_rank .. best_rank + n_tied - 1``.

        ``"split"`` averages the block's ranks' payouts; ``"first"`` returns the best rank's payout.
        """
        if n_tied <= 0:
            raise ValueError("n_tied must be positive.")
        if self.tie_split == "first":
            return self.payout_for_rank(best_rank)
        # "split": equal division of the block's total payout (the standard pool tie-split).
        total = sum(self.payout_for_rank(best_rank + i) for i in range(n_tied))
        return total / n_tied


class FocalInflationConfig(BaseModel):
    """The κ focal-inflation hyperparameters (ADR-0013). EVERY κ is an UNMEASURED prior.

    Scorito publishes no ownership, so these encode the only genuine BEHAVIOURAL edge — the crowd
    over-concentrates on focal points BEYOND what the de-vigged market implies. Each κ ∈ [0, ∞):
    κ=0 recovers the market (a :class:`scorito_jointopt.field.MarketField`); κ>0 tilts opponent mass
    toward the focal pick. Defaults are CONSERVATIVE (mild tilt) per ADR-0013's "ship the cheap robust
    version first" and the EV-efficiency ceiling (~90% of EV in low-separation categories).

    The κ values are applied as a MULTIPLICATIVE FOCAL BOOST on the market distribution: the focal
    cells are multiplied by ``(1 + κ)`` and the distribution is renormalized
    (``p_focal ∝ p_market·(1 + κ)`` at the focal point, others unchanged then renormalized) — so κ=0 is
    exactly the market and larger κ piles more mass on the focal point. See ``field._tilt_toward``.
    """

    model_config = ConfigDict(frozen=True)

    # champion: crowd over-backs the single market favourite. κ tilts champion-pick mass toward the top.
    kappa_champion: float = 0.6
    # draw over-pick: the crowd picks draws above the ~20% base rate as a "safe" hedge.
    kappa_draw: float = 0.4
    # decisive-score inflation: the crowd anchors on canonical decisive scores (1-0/2-0/3-0) over
    # realistic but less "clean" scores. Applied to the focal decisive-score set per match.
    kappa_decisive: float = 0.5
    # top-topscorer herd: the crowd piles onto the single most obvious topscorer (and team).
    kappa_topscorer: float = 0.8
    # The canonical decisive scores the crowd over-picks (home/away symmetric set per match).
    decisive_scores: tuple[tuple[int, int], ...] = ((1, 0), (2, 0), (3, 0))


class MixedFieldConfig(BaseModel):
    """Composition knobs for :class:`scorito_jointopt.field.MixedField` (the realistic 1M-pool field).

    A real large pool is mostly SHARP entrants who play near the EV-argmax (modal/argmax scoreline per
    match, the market-favourite champion, the top topscorers by E[goals]) plus a CASUAL/herd tail that
    over-concentrates on focal points. An all-focal field (the old :class:`FocalInflationField`) is too
    EASY to beat — every opponent is a noisy DRAW from the tilted market, scoring well below an EV-argmax
    entry — so our near-optimal entry wins implausibly often (the live build saw p_win≈0.52 vs 80
    opponents). Mixing in sharp opponents makes the field harder and p_win trustworthy.

    ``sharp_fraction`` is an UNMEASURED ASSUMPTION (exactly like the κ priors on
    :class:`FocalInflationConfig`): Scorito publishes no skill distribution, so the sharp/casual split is a
    directional prior, NOT a measured quantity. The default ~0.7 encodes "most of a large pool plays close
    to the chalk." ``sharp_fraction=0`` recovers a pure :class:`FocalInflationField`; ``sharp_fraction=1``
    is an all-sharp field.

    ``sharp_second_best_p`` adds small CRN noise to the sharp cohort: each sharp opponent picks the 2nd-best
    EV scoreline (instead of the argmax) per match with this probability, so the sharp entries are NOT
    identical clones (which would degenerate the field's tie structure). Also UNMEASURED.
    """

    model_config = ConfigDict(frozen=True)

    # fraction of opponents drawn as SHARP (near-EV-argmax) entrants; the rest are focal/casual. UNMEASURED.
    sharp_fraction: float = 0.7
    # per-match probability a sharp opponent takes the 2nd-best EV scoreline instead of the argmax (CRN
    # noise so sharp entries are not identical clones). UNMEASURED.
    sharp_second_best_p: float = 0.15
    # the focal-inflation prior driving the casual/herd tail (and a MixedField's champion_ownership view).
    focal: FocalInflationConfig = Field(default_factory=FocalInflationConfig)


def normalized_shares(raw: Mapping[str, float]) -> dict[str, float]:
    """Normalize a non-negative share map to sum to 1; empty / all-zero -> uniform.

    Used to defensively renormalize per-team player scoring shares (a degenerate all-zero team falls back
    to a uniform split over its players rather than dropping its goals).
    """
    keys = list(raw)
    if not keys:
        return {}
    total = sum(max(0.0, raw[k]) for k in keys)
    if total <= 0.0:
        u = 1.0 / len(keys)
        return {k: u for k in keys}
    return {k: max(0.0, raw[k]) / total for k in keys}
