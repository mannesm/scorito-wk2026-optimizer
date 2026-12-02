"""Derive per-team strengths for the WP5 tournament Monte Carlo from the per-match ScoreGrids.

The market grids carry inverted goal expectations (lambda_home/lambda_away). A team's group-stage
mean *supremacy* (goals it is expected to score minus concede, averaged over its 3 group matches) is a
clean, market-anchored scalar rating. We map it through ``TeamStrength.from_rating`` so the champion
forecast ranks teams by their market-implied strength. (Avoids depending on WP5's internal goal model.)
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence

import structlog
from scorito_contracts import FixtureDraw, Match, OddsSnapshot, ScoreGrid
from scorito_topscorers import TeamXGContext
from scorito_tournament import MonteCarloTournament, TeamStrength

log = structlog.get_logger(__name__)

# Default rating_scale grid the calibration scans (the heuristic 0.5 is the centre). A coarse scan is
# enough — the champion marginal is monotone-ish in the scale (a larger scale sharpens the favorites).
DEFAULT_RATING_SCALE_CANDIDATES: tuple[float, ...] = (0.25, 0.4, 0.5, 0.65, 0.8, 1.0, 1.25)


def team_strengths_from_grids(
    fixtures: FixtureDraw,
    grids: list[ScoreGrid],
    *,
    rating_scale: float = 0.5,
) -> dict[str, TeamStrength]:
    """martj42_name -> TeamStrength (the WP5 format/forecast key), from each team's mean group-stage
    supremacy across its match grids."""
    match_by_id = {m.match_id: m for m in fixtures.matches}
    per_team_sup: dict[str, list[float]] = {}

    for g in grids:
        m = match_by_id.get(g.match_id)
        if m is None:
            continue
        lam_h = g.lambda_home if g.lambda_home is not None else _expected_goals(g, home=True)
        lam_a = g.lambda_away if g.lambda_away is not None else _expected_goals(g, home=False)
        per_team_sup.setdefault(m.home.martj42_name, []).append(lam_h - lam_a)
        per_team_sup.setdefault(m.away.martj42_name, []).append(lam_a - lam_h)

    # every team in the draw must be covered (keyed by the WP5 format identifier = martj42_name).
    # Groups partition the teams (the format loader forbids a team in two groups), so iterate
    # directly — no set/dedup needed (and TeamRef in a set trips pyright's reportUnhashable).
    strengths: dict[str, TeamStrength] = {}
    for team in (t for teams in fixtures.groups.values() for t in teams):
        sups = per_team_sup.get(team.martj42_name, [])
        rating = (statistics.fmean(sups) if sups else 0.0) * rating_scale
        strengths[team.martj42_name] = TeamStrength.from_rating(rating)
    log.info("team_strengths", n_teams=len(strengths))
    return strengths


def attack_e_goals_by_iso3(
    fixtures: FixtureDraw,
    grids: list[ScoreGrid],
) -> dict[str, float]:
    """iso3 -> mean group-stage ATTACKING expected goals (the team's own lambda across its grids).

    Reuses the same lambda extraction as :func:`team_strengths_from_grids` but keeps only the team's
    OWN attacking expectation (lambda_home for the home side, lambda_away for the away side) — NOT the
    supremacy (attack − defence) — and keys by ``iso3`` (the topscorer-side identifier), so the result
    feeds ``scorito_topscorers.team_pen_rates`` (a team that attacks more wins more penalties). A team
    with no grids is simply absent (the fold-in then falls back to the flat base for it).
    """
    match_by_id = {m.match_id: m for m in fixtures.matches}
    per_team_atk: dict[str, list[float]] = {}
    for g in grids:
        m = match_by_id.get(g.match_id)
        if m is None:
            continue
        lam_h = g.lambda_home if g.lambda_home is not None else _expected_goals(g, home=True)
        lam_a = g.lambda_away if g.lambda_away is not None else _expected_goals(g, home=False)
        per_team_atk.setdefault(m.home.iso3, []).append(lam_h)
        per_team_atk.setdefault(m.away.iso3, []).append(lam_a)
    return {iso3: statistics.fmean(vals) for iso3, vals in per_team_atk.items() if vals}


def _side_xg(grid: ScoreGrid, *, home: bool) -> float:
    """A side's own xG in a match: its grid lambda (the de-vigged market xG), matrix fallback."""
    lam = grid.lambda_home if home else grid.lambda_away
    return lam if lam is not None else _expected_goals(grid, home=home)


def team_xg_total_by_iso3(
    fixtures: FixtureDraw,
    grids: Sequence[ScoreGrid],
) -> dict[str, float]:
    """iso3 -> team's OWN xG summed over ALL its phase matches (from the de-vigged grids).

    The full-phase goal total the topscorer share is applied to (a side's grid lambda is its xG that
    match). A team absent from the grids is omitted. Orchestration-side (where the grids live)."""
    match_by_id = {m.match_id: m for m in fixtures.matches}
    total: dict[str, float] = {}
    for g in grids:
        m = match_by_id.get(g.match_id)
        if m is None:
            continue
        total[m.home.iso3] = total.get(m.home.iso3, 0.0) + _side_xg(g, home=True)
        total[m.away.iso3] = total.get(m.away.iso3, 0.0) + _side_xg(g, home=False)
    return total


def team_xg_context_by_iso3(
    fixtures: FixtureDraw,
    grids: Sequence[ScoreGrid],
    snapshots_by_team: Mapping[str, Sequence[OddsSnapshot]],
    event_to_match: Mapping[str, Match],
) -> dict[str, TeamXGContext]:
    """iso3 -> TeamXGContext for the opponent-difficulty-aware topscorer aggregation (WP4 / R8).

    The anytime-scorer books exist this far out only for each team's matchday-1 match (and even a
    booked match may not list a given player), so a player's matched lambda prices a SUBSET of his
    team's matches. To avoid extrapolating that (often easy) priced opponent to every match, the
    topscorer aggregator needs, per team: (a) the team's OWN xG in each of its BOOKED matches ALIGNED
    1:1 to the snapshot list the provider holds (so it can pick out exactly the matches a given player
    matched in), and (b) the team's OWN xG over the WHOLE phase. Both read from the SAME de-vigged
    grids (``_side_xg``).

    ``snapshots_by_team`` is the EXACT provider map (iso3 -> snapshot list, in order). Each snapshot's
    ``match_id`` is an EVENT id; ``event_to_match`` maps that event id -> the fixture ``Match`` (the
    pipeline's ``event_to_match`` output). The aligned xG list is built in the SAME order as the
    snapshot list so index ``i`` is the team's xG in ``snapshots[i]``'s match. A snapshot whose
    match/grid is missing contributes ``0.0`` (it cannot anchor a share). Stays orchestration-side;
    PASSED INTO the topscorer provider so ``scorito_topscorers`` never imports orchestration.
    """
    grid_by_match_id = {g.match_id: g for g in grids}
    xg_total = team_xg_total_by_iso3(fixtures, grids)

    out: dict[str, TeamXGContext] = {}
    for iso3, snaps in snapshots_by_team.items():
        aligned: list[float] = []
        for ss in snaps:
            m = event_to_match.get(ss.match_id)
            xg = 0.0
            if m is not None:
                g = grid_by_match_id.get(m.match_id)
                if g is not None:
                    xg = _side_xg(g, home=(m.home.iso3 == iso3))
            aligned.append(xg)
        out[iso3] = TeamXGContext(
            xg_by_snapshot_index=tuple(aligned),
            xg_total=xg_total.get(iso3, sum(aligned)),
        )
    return out


def _expected_goals(grid: ScoreGrid, *, home: bool) -> float:
    """Fallback E[goals] for a side directly from the grid matrix (if lambda not stored)."""
    total = 0.0
    for i, row in enumerate(grid.matrix):
        for j, p in enumerate(row):
            total += p * (i if home else j)
    return total


def _kl_divergence(
    market: Mapping[str, float], sim: Mapping[str, float], *, keys: Sequence[str]
) -> float:
    """KL(market || sim) over ``keys`` only, each side re-normalized over that subset.

    Restricting to the top-``keys`` (the futures' most-probable teams) focuses the fit on the teams
    that matter for the champion decision and avoids the long noisy tail of ~0-probability teams. A
    tiny floor on the sim mass keeps KL finite when a candidate scale never simulates a given champion.
    """
    eps = 1e-9
    m_sub = {k: market.get(k, 0.0) for k in keys}
    s_sub = {k: sim.get(k, 0.0) for k in keys}
    mz = sum(m_sub.values()) or 1.0
    sz = sum(s_sub.values()) or 1.0
    kl = 0.0
    for k in keys:
        p = m_sub[k] / mz
        q = max(s_sub[k] / sz, eps)
        if p > 0.0:
            kl += p * math.log(p / q)
    return kl


def calibrate_rating_scale(
    fixtures: FixtureDraw,
    grids: list[ScoreGrid],
    futures: Mapping[str, float],
    *,
    candidates: Sequence[float] = DEFAULT_RATING_SCALE_CANDIDATES,
    n_sims: int = 3_000,
    seed: int = 1729,
    top_k: int = 15,
    simulator: MonteCarloTournament | None = None,
) -> tuple[float, dict[float, float]]:
    """Scan ``candidates`` and return the ``rating_scale`` whose simulated champion marginal best
    matches the de-vigged ``futures`` (KL over the top-``top_k`` futures teams), plus the per-candidate
    KL scores.

    For each candidate scale we re-derive strengths (:func:`team_strengths_from_grids` at that scale),
    run a SMALL forecast (``n_sims``, deterministic ``seed``), and score the sim's P(champion) against
    the market futures via :func:`_kl_divergence` over the market's top-``top_k`` teams. The scale with
    the lowest KL wins — i.e. the bracket sim is calibrated so its champion marginal is
    market-consistent (for the contrarian rich-universe sampling; ADR-0003 keeps the market primary).

    OFFLINE + deterministic: ``simulator`` injects a small synthetic-format ``MonteCarloTournament`` in
    tests; production passes ``None`` -> ``from_config`` (the real 48-team draw). ``futures`` is keyed
    by martj42_name (the forecast key), matching the sim's team tokens. Raises ``ValueError`` on empty
    inputs.
    """
    if not candidates:
        raise ValueError("calibrate_rating_scale: no candidate scales to scan.")
    if not futures:
        raise ValueError("calibrate_rating_scale: empty market futures.")
    mc = simulator or MonteCarloTournament.from_config()
    # the top-k market teams drive the fit (the champion decision lives in the head of the distribution)
    top_keys = sorted(futures, key=lambda k: futures[k], reverse=True)[: max(1, top_k)]

    scores: dict[float, float] = {}
    for scale in candidates:
        strengths = team_strengths_from_grids(fixtures, grids, rating_scale=scale)
        forecast = mc.forecast(strengths, n_sims=n_sims, seed=seed)
        sim_marginal = {k: band.p for k, band in forecast.p_champion.items()}
        scores[scale] = _kl_divergence(futures, sim_marginal, keys=top_keys)
    best = min(scores, key=lambda s: scores[s])
    log.info(
        "calibrate_rating_scale",
        best=best,
        best_kl=round(scores[best], 5),
        scores={s: round(v, 5) for s, v in scores.items()},
        top_k=len(top_keys),
        n_sims=n_sims,
    )
    return best, scores


def divergence_sim_vs_market(
    fixtures: FixtureDraw,
    grids: list[ScoreGrid],
    futures: Mapping[str, float],
    *,
    rating_scale: float = 0.5,
    n_sims: int = 3_000,
    seed: int = 1729,
    top_k: int = 15,
    simulator: MonteCarloTournament | None = None,
) -> float:
    """KL(market || sim) at a FIXED ``rating_scale`` — the gap between the current sim champion marginal
    and the de-vigged futures (so the pipeline can LOG the divergence even when not recalibrating)."""
    if not futures:
        raise ValueError("divergence_sim_vs_market: empty market futures.")
    mc = simulator or MonteCarloTournament.from_config()
    top_keys = sorted(futures, key=lambda k: futures[k], reverse=True)[: max(1, top_k)]
    strengths = team_strengths_from_grids(fixtures, grids, rating_scale=rating_scale)
    forecast = mc.forecast(strengths, n_sims=n_sims, seed=seed)
    sim_marginal = {k: band.p for k, band in forecast.p_champion.items()}
    return _kl_divergence(futures, sim_marginal, keys=top_keys)
