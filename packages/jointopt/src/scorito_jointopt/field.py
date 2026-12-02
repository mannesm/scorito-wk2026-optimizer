"""The field model (the opponents) — ADR-0013 focal-inflation prior. NO scraping.

Scorito exposes NO ownership, and every accessible proxy is itself bookmaker-odds-driven (≈1:1 with our
de-vigged grid). The ONLY genuine, exploitable signal is BEHAVIOURAL: the crowd over-concentrates on a
handful of FOCAL POINTS beyond what the market implies — the favourite champion, draws, the canonical
decisive scores (1-0/2-0/3-0), and the single most obvious topscorer. :class:`FocalInflationField` builds
synthetic opponent entries from the MARKET (de-vigged grids + champion futures + topscorer E[goals]) tilted
toward those focal points by tunable κ params; :class:`MarketField` (κ=0) draws opponents straight from the
market — the NULL comparison.

Each opponent is a full :class:`~scorito_jointopt.types.EntryCandidate` (72 scorelines + topscorer slate +
champion), sampled deterministically from the tilted distributions given a seed (offline + reproducible).

THE κ HYPERPARAMETERS ARE UNMEASURED PRIORS (documented on
:class:`~scorito_jointopt.types.FocalInflationConfig`):
defaults are CONSERVATIVE. The tilt is a MULTIPLICATIVE FOCAL BOOST of the market distribution: the focal
cells are multiplied by ``(1 + κ)`` and the distribution renormalized, so κ=0 is exactly the market and
larger κ piles more mass on the focal point. This is directional only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import structlog
from scorito_contracts import (
    ChampionPick,
    FixtureDraw,
    Phase,
    Player,
    Position,
    ScoreGrid,
    ScoringRules,
    TeamRef,
    TopscorerPick,
)

from .types import EntryCandidate, FocalInflationConfig, MixedFieldConfig

log = structlog.get_logger(__name__)


@runtime_checkable
class FieldModel(Protocol):
    """Produces synthetic opponent entries sampled from a (tilted) market ownership distribution."""

    def sample(
        self,
        n_opponents: int,
        *,
        draw: FixtureDraw,
        grids: Sequence[ScoreGrid],
        champion_probs: Mapping[str, float],
        topscorer_e_goals: Mapping[str, float],
        rng: np.random.Generator,
    ) -> list[EntryCandidate]:
        """Sample ``n_opponents`` full opponent :class:`EntryCandidate` from the field distribution."""
        ...

    def champion_ownership(self, champion_probs: Mapping[str, float]) -> dict[str, float]:
        """The field's champion pick-share distribution (tilted), iso3/key -> p_pick."""
        ...


def _tilt_toward(probs: np.ndarray, focal_mask: np.ndarray, kappa: float) -> np.ndarray:
    """Multiply ``probs`` at ``focal_mask`` cells by ``(1 + kappa)`` and renormalize.

    κ=0 returns the (renormalized) input unchanged; κ>0 over-weights the focal cells (the crowd's focal
    over-concentration). All-zero or empty inputs return a uniform distribution (defensive).
    """
    p = np.array(probs, dtype=float)
    p = np.clip(p, 0.0, None)
    total = p.sum()
    if total <= 0.0:
        return np.full(p.shape, 1.0 / p.size) if p.size else p
    p = p / total
    if kappa > 0.0:
        p = p * (1.0 + kappa * focal_mask)
        p = p / p.sum()
    return p


def _grid_to_scoreline_dist(
    grid: ScoreGrid, config: FocalInflationConfig
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Flatten a ScoreGrid to ``(cells, probs)`` and apply the draw + decisive-score focal tilts.

    Draws (i == j) are up-weighted by ``kappa_draw``; the canonical decisive scores in
    ``config.decisive_scores`` (and their away-mirror) are up-weighted by ``kappa_decisive``. Both tilts
    compose (a cell that is both — none, since draws aren't decisive — would stack, but they are disjoint).
    """
    cells: list[tuple[int, int]] = []
    base: list[float] = []
    for i, row in enumerate(grid.matrix):
        for j, p in enumerate(row):
            cells.append((i, j))
            base.append(p)
    probs = np.array(base, dtype=float)

    draw_mask = np.array([1.0 if i == j else 0.0 for (i, j) in cells])
    decisive_set: set[tuple[int, int]] = set()
    for h, a in config.decisive_scores:
        decisive_set.add((h, a))
        decisive_set.add((a, h))  # away-mirror (0-1/0-2/0-3)
    decisive_mask = np.array([1.0 if (i, j) in decisive_set else 0.0 for (i, j) in cells])

    probs = _tilt_toward(probs, draw_mask, config.kappa_draw)
    probs = _tilt_toward(probs, decisive_mask, config.kappa_decisive)
    return cells, probs


def _champion_dist(
    champion_probs: Mapping[str, float], config: FocalInflationConfig
) -> tuple[list[str], np.ndarray]:
    """Champion keys + tilted pick-shares: the single market favourite is boosted by ``kappa_champion``."""
    keys = list(champion_probs)
    probs = np.array([max(0.0, champion_probs[k]) for k in keys], dtype=float)
    if probs.size == 0:
        return keys, probs
    favourite = int(np.argmax(probs)) if probs.sum() > 0 else 0
    focal = np.zeros(probs.shape)
    focal[favourite] = 1.0
    return keys, _tilt_toward(probs, focal, config.kappa_champion)


def _topscorer_dist(
    topscorer_e_goals: Mapping[str, float], config: FocalInflationConfig
) -> tuple[list[str], np.ndarray]:
    """Topscorer player keys + tilted pick-shares (∝ E[goals]); the top-1 boosted by ``kappa_topscorer``."""
    keys = list(topscorer_e_goals)
    probs = np.array([max(0.0, topscorer_e_goals[k]) for k in keys], dtype=float)
    if probs.size == 0:
        return keys, probs
    top = int(np.argmax(probs)) if probs.sum() > 0 else 0
    focal = np.zeros(probs.shape)
    focal[top] = 1.0
    return keys, _tilt_toward(probs, focal, config.kappa_topscorer)


class _MarketFieldBase:
    """Shared sampling machinery for the focal + null field models, parametrized by a κ config."""

    def __init__(
        self,
        rules: ScoringRules,
        config: FocalInflationConfig,
        *,
        players_by_key: Mapping[str, Player] | None = None,
        team_refs: Mapping[str, TeamRef] | None = None,
        phase: Phase = Phase.GROUP,
    ) -> None:
        self.rules = rules
        self.config = config
        self.players_by_key = dict(players_by_key or {})
        self.team_refs = dict(team_refs or {})
        self.phase = phase

    # -- the public FieldModel surface --------------------------------------------------------------

    def champion_ownership(self, champion_probs: Mapping[str, float]) -> dict[str, float]:
        keys, probs = _champion_dist(champion_probs, self.config)
        return {keys[i]: float(probs[i]) for i in range(len(keys))}

    def sample(
        self,
        n_opponents: int,
        *,
        draw: FixtureDraw,
        grids: Sequence[ScoreGrid],
        champion_probs: Mapping[str, float],
        topscorer_e_goals: Mapping[str, float],
        rng: np.random.Generator,
    ) -> list[EntryCandidate]:
        if n_opponents <= 0:
            return []
        # Per-match tilted scoreline distributions + the match orientation (home/away iso3).
        grid_by_id = {g.match_id: g for g in grids}
        match_dists: list[tuple[str, list[tuple[int, int]], np.ndarray]] = []
        for m in draw.matches:
            if m.phase is not self.phase:
                continue
            g = grid_by_id.get(m.match_id)
            if g is None:
                raise ValueError(f"Field sampling: no grid for match {m.match_id!r}.")
            cells, probs = _grid_to_scoreline_dist(g, self.config)
            match_dists.append((m.match_id, cells, probs))

        champ_keys, champ_probs = _champion_dist(champion_probs, self.config)
        ts_keys, ts_probs = _topscorer_dist(topscorer_e_goals, self.config)
        topscorer_count = self.rules.topscorer_count(self.phase)

        opponents: list[EntryCandidate] = []
        for _ in range(n_opponents):
            scorelines: dict[str, tuple[int, int]] = {}
            for match_id, cells, probs in match_dists:
                idx = int(rng.choice(len(cells), p=probs))
                scorelines[match_id] = cells[idx]
            champion = self._sample_champion(champ_keys, champ_probs, rng)
            topscorers = self._sample_topscorers(ts_keys, ts_probs, topscorer_count, rng)
            opponents.append(
                EntryCandidate(
                    phase=self.phase,
                    scorelines=scorelines,
                    topscorers=topscorers,
                    champion=champion,
                )
            )
        return opponents

    # -- champion / topscorer sampling ---------------------------------------------------------------

    def _sample_champion(
        self, keys: list[str], probs: np.ndarray, rng: np.random.Generator
    ) -> ChampionPick:
        if not keys:
            raise ValueError("Field sampling: empty champion distribution.")
        key = keys[int(rng.choice(len(keys), p=probs))]
        team = self.team_refs.get(key) or TeamRef(iso3=key, display=key, martj42_name=key)
        return ChampionPick(team=team, p_champion=0.0, expected_points=0.0, ownership_estimate=None)

    def _sample_topscorers(
        self, keys: list[str], probs: np.ndarray, count: int, rng: np.random.Generator
    ) -> tuple[TopscorerPick, ...]:
        if not keys:
            return ()
        k = min(count, len(keys))
        # Sample WITHOUT replacement (a real opponent picks distinct topscorers).
        chosen_idx = rng.choice(len(keys), size=k, replace=False, p=probs)
        picks: list[TopscorerPick] = []
        for i in chosen_idx:
            key = keys[int(i)]
            player = self.players_by_key.get(key)
            if player is None:
                # Synthesize a minimal ATT player keyed by the player_id (no real Player supplied).
                player = Player(
                    player_id=key,
                    display=key,
                    team=TeamRef(iso3=(key[:3].upper() or "XXX"), display=key, martj42_name=key),
                    position=Position.ATT,
                )
            picks.append(
                TopscorerPick(phase=self.phase, player=player, expected_goals=0.0, expected_points=0.0)
            )
        return tuple(picks)


class FocalInflationField(_MarketFieldBase):
    """The robust default (ADR-0013): market core + a focal-inflation tilt by the κ params.

    Build with the real ``FocalInflationConfig`` (defaults are conservative). The crowd over-picks the
    favourite champion / draws / decisive 1-0,2-0,3-0 / the top topscorer; κ=0 on any axis disables that
    tilt for that axis. Pass ``players_by_key`` / ``team_refs`` to embed real ``Player`` / ``TeamRef``
    objects in the sampled opponents (else minimal synthetic refs are used).
    """

    def __init__(
        self,
        rules: ScoringRules,
        config: FocalInflationConfig | None = None,
        *,
        players_by_key: Mapping[str, Player] | None = None,
        team_refs: Mapping[str, TeamRef] | None = None,
        phase: Phase = Phase.GROUP,
    ) -> None:
        super().__init__(
            rules,
            config or FocalInflationConfig(),
            players_by_key=players_by_key,
            team_refs=team_refs,
            phase=phase,
        )


class MarketField(_MarketFieldBase):
    """The NULL comparison: κ=0 everywhere — opponents drawn straight from the de-vigged market.

    Used in the field A/B (focal-inflation ON vs OFF) to quantify the INCREMENTAL effect of the focal
    over-concentration layer (ADR-0013 §7). Captures the crowd's market-anchored central tendency only.
    """

    def __init__(
        self,
        rules: ScoringRules,
        *,
        players_by_key: Mapping[str, Player] | None = None,
        team_refs: Mapping[str, TeamRef] | None = None,
        phase: Phase = Phase.GROUP,
    ) -> None:
        zero = FocalInflationConfig(
            kappa_champion=0.0, kappa_draw=0.0, kappa_decisive=0.0, kappa_topscorer=0.0
        )
        super().__init__(
            rules, zero, players_by_key=players_by_key, team_refs=team_refs, phase=phase
        )


class MixedField:
    """A REALISTIC large-pool field: a SHARP near-EV-argmax majority + a focal/casual herd tail (ADR-0013).

    The pure :class:`FocalInflationField` samples EVERY opponent as a noisy DRAW from the tilted market, so
    every opponent scores well below an EV-argmax entry and our near-optimal entry beats the synthetic field
    far too easily (the live build measured p_win≈0.52 vs 80 opponents — implausible). A real ~1M pool is
    dominated by SHARP entrants who play close to the chalk (the modal/argmax scoreline per match, the
    market-favourite champion, the top topscorers by E[goals]); the rest are the focal/casual herd. Mixing
    the two makes the field HARDER and ``p_win`` / ``e_prize`` trustworthy.

    Implements the :class:`FieldModel` Protocol (``sample`` + ``champion_ownership``). It COMPOSES the
    existing machinery: the focal tail is a delegated :class:`FocalInflationField`, and the sharp cohort is
    built from the SAME EV-argmax logic the EV pipeline uses (``scorelines.expected_points`` +
    ``rank_surface`` per grid, the top champion by futures, the top topscorers by E[goals]), with small CRN
    noise (``sharp_second_best_p``) so the sharp entries are not identical clones.

    ``config.sharp_fraction`` (default ~0.7) is an UNMEASURED prior (documented on
    :class:`~scorito_jointopt.types.MixedFieldConfig`): ``sharp_fraction=0`` recovers a pure
    :class:`FocalInflationField`; ``sharp_fraction=1`` is an all-sharp field.
    """

    def __init__(
        self,
        rules: ScoringRules,
        config: MixedFieldConfig | None = None,
        *,
        players_by_key: Mapping[str, Player] | None = None,
        team_refs: Mapping[str, TeamRef] | None = None,
        phase: Phase = Phase.GROUP,
    ) -> None:
        cfg = config or MixedFieldConfig()
        if not 0.0 <= cfg.sharp_fraction <= 1.0:
            raise ValueError(
                f"MixedField: sharp_fraction must be in [0, 1]; got {cfg.sharp_fraction}."
            )
        self.rules = rules
        self.config = cfg
        self.players_by_key = dict(players_by_key or {})
        self.team_refs = dict(team_refs or {})
        self.phase = phase
        # The focal/casual tail reuses the existing FocalInflationField machinery verbatim.
        self._focal = FocalInflationField(
            rules, cfg.focal, players_by_key=players_by_key, team_refs=team_refs, phase=phase
        )

    # -- the public FieldModel surface --------------------------------------------------------------

    def champion_ownership(self, champion_probs: Mapping[str, float]) -> dict[str, float]:
        """The field's champion pick-share (the focal-tilted view; the sharp cohort also backs the top)."""
        return self._focal.champion_ownership(champion_probs)

    def sample(
        self,
        n_opponents: int,
        *,
        draw: FixtureDraw,
        grids: Sequence[ScoreGrid],
        champion_probs: Mapping[str, float],
        topscorer_e_goals: Mapping[str, float],
        rng: np.random.Generator,
    ) -> list[EntryCandidate]:
        """Sample ``n_opponents`` = ``round(sharp_fraction·n)`` SHARP + the rest FOCAL opponents.

        Deterministic given ``rng``: the sharp cohort is drawn first (consuming the sharp-noise stream),
        then the focal tail from the SAME generator — so a fixed seed reproduces the field exactly.
        """
        if n_opponents <= 0:
            return []
        n_sharp = int(round(self.config.sharp_fraction * n_opponents))
        n_sharp = max(0, min(n_sharp, n_opponents))
        n_focal = n_opponents - n_sharp

        sharp = self._sample_sharp(n_sharp, draw=draw, grids=grids, champion_probs=champion_probs,
                                   topscorer_e_goals=topscorer_e_goals, rng=rng)
        focal = (
            self._focal.sample(
                n_focal, draw=draw, grids=grids, champion_probs=champion_probs,
                topscorer_e_goals=topscorer_e_goals, rng=rng,
            )
            if n_focal > 0
            else []
        )
        return sharp + focal

    # -- the sharp cohort ---------------------------------------------------------------------------

    def _ev_ranked_by_match(
        self, draw: FixtureDraw, grids: Sequence[ScoreGrid]
    ) -> dict[str, list[tuple[int, int]]]:
        """Per-match EV-ranked scoreline candidates (the SAME ranking the EV pipeline ships).

        Reuses ``scorelines.expected_points`` + ``rank_surface`` so a sharp opponent's per-match pick is the
        EV-argmax (top-1) — exactly what a skilled entrant plays — with the 2nd-best available for noise.
        """
        from scorito_scorelines import expected_points, rank_surface

        grid_by_id = {g.match_id: g for g in grids}
        ranked: dict[str, list[tuple[int, int]]] = {}
        for m in draw.matches:
            if m.phase is not self.phase:
                continue
            g = grid_by_id.get(m.match_id)
            if g is None:
                raise ValueError(f"Field sampling: no grid for match {m.match_id!r}.")
            surface = expected_points(g, self.phase, self.rules)
            order = rank_surface(surface)
            ranked[m.match_id] = [(h, a) for (h, a, _ev) in order[:2]] or [(0, 0)]
        return ranked

    def _sample_sharp(
        self,
        n_sharp: int,
        *,
        draw: FixtureDraw,
        grids: Sequence[ScoreGrid],
        champion_probs: Mapping[str, float],
        topscorer_e_goals: Mapping[str, float],
        rng: np.random.Generator,
    ) -> list[EntryCandidate]:
        """``n_sharp`` near-EV-argmax opponents: argmax scorelines (small noise) + top champion + top TS."""
        if n_sharp <= 0:
            return []
        ev_ranked = self._ev_ranked_by_match(draw, grids)
        champion = self._sharp_champion(champion_probs)
        topscorers = self._sharp_topscorers(topscorer_e_goals)
        second_p = float(self.config.sharp_second_best_p)

        opponents: list[EntryCandidate] = []
        for _ in range(n_sharp):
            scorelines: dict[str, tuple[int, int]] = {}
            for match_id, picks in ev_ranked.items():
                # Argmax by default; with prob sharp_second_best_p take the 2nd-best EV pick (CRN noise).
                use_second = len(picks) > 1 and second_p > 0.0 and rng.random() < second_p
                scorelines[match_id] = picks[1] if use_second else picks[0]
            opponents.append(
                EntryCandidate(
                    phase=self.phase,
                    scorelines=scorelines,
                    topscorers=topscorers,
                    champion=champion,
                )
            )
        return opponents

    def _sharp_champion(self, champion_probs: Mapping[str, float]) -> ChampionPick:
        """The market-favourite champion (top by futures) — what a sharp entrant backs."""
        if not champion_probs:
            raise ValueError("MixedField: empty champion distribution.")
        key = max(champion_probs, key=lambda k: champion_probs[k])
        team = self.team_refs.get(key) or TeamRef(iso3=key, display=key, martj42_name=key)
        return ChampionPick(team=team, p_champion=0.0, expected_points=0.0, ownership_estimate=None)

    def _sharp_topscorers(
        self, topscorer_e_goals: Mapping[str, float]
    ) -> tuple[TopscorerPick, ...]:
        """The top-``count`` topscorers by E[goals] — the sharp slate (deterministic, no draw)."""
        count = self.rules.topscorer_count(self.phase)
        if not topscorer_e_goals or count <= 0:
            return ()
        top_keys = sorted(topscorer_e_goals, key=lambda k: topscorer_e_goals[k], reverse=True)[:count]
        picks: list[TopscorerPick] = []
        for key in top_keys:
            player = self.players_by_key.get(key)
            if player is None:
                player = Player(
                    player_id=key,
                    display=key,
                    team=TeamRef(iso3=(key[:3].upper() or "XXX"), display=key, martj42_name=key),
                    position=Position.ATT,
                )
            picks.append(
                TopscorerPick(phase=self.phase, player=player, expected_goals=0.0, expected_points=0.0)
            )
        return tuple(picks)
