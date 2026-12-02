"""The end-to-end build-entry pipeline (thin glue over WP1-WP6 + WP5)."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field

import structlog
from scorito_contracts import (
    ChampionPick,
    Entry,
    FixtureDraw,
    GroupStandingProbs,
    MarketKey,
    Match,
    Phase,
    Player,
    Region,
    ScoreGrid,
    ScorelinePick,
    ScoringRules,
    TopscorerPick,
    get_settings,
    load_players,
)
from scorito_data import (
    OddsBudget,
    ParquetCache,
    build_bundle,
    fetch_outright_futures,
    fetch_scorer_odds,
)
from scorito_match_model import (
    RHO,
    MatchModelService,
    ReproductionError,
    build_market_grid,
    devig,
    invert_to_lambdas,
)
from scorito_scorelines import ScorelineService, predicted_table, standings_ev
from scorito_strategy import StrategyOutputs, StrategyService
from scorito_topscorers import (
    EGoalsProvider,
    MarketEGoalsProvider,
    PenaltyFoldinProvider,
    TopscorerService,
    get_topscorers_settings,
    load_penalty_takers,
    team_pen_rates,
)
from scorito_tournament import (
    MonteCarloTournament,
    best_champion_pick_from_forecast,
    champion_pick_from_market,
)

from .champion_market import champion_futures_from_outrights, team_refs_by_martj42
from .errors import PipelineError
from .odds_join import event_to_match, join_odds_to_fixtures
from .strengths import (
    attack_e_goals_by_iso3,
    calibrate_rating_scale,
    divergence_sim_vs_market,
    team_strengths_from_grids,
    team_xg_context_by_iso3,
)

log = structlog.get_logger(__name__)


@dataclass
class PipelineResult:
    entry: Entry
    outputs: StrategyOutputs
    grids: list[ScoreGrid] = field(default_factory=list)
    standings: dict[str, GroupStandingProbs] = field(default_factory=dict)
    odds_coverage: int = 0  # how many of the 72 matches used a MARKET grid
    notes: list[str] = field(default_factory=list)
    # --- artifacts the (opt-in) contrarian path REUSES (no re-fetch of odds). All optional with
    # empty defaults so the EV public surface is byte-for-byte unchanged; they are populated by the
    # async builder below and consumed only by contrarian.build_contrarian_entry. ---
    artifacts: PipelineArtifacts | None = None


@dataclass
class PipelineArtifacts:
    """The already-computed EV artifacts the contrarian engine consumes (ADR-0012 §"Integration path").

    Carried so ``contrarian.build_contrarian_entry`` can run the joint optimizer over the SAME grids /
    fixtures / EV picks / strengths WITHOUT re-fetching odds. All team-keyed maps here key by the WP5
    format identifier (``martj42_name``) so they line up with the ``RichUniverse`` the tournament sim
    emits (the cross-layer naming contract; see ``contrarian._assert_team_naming_consistent``).
    """

    rules: ScoringRules
    fixtures: FixtureDraw
    grids: list[ScoreGrid]  # the per-match de-vigged grids (the joint search re-ranks scorelines here)
    scorelines: list[ScorelinePick]
    topscorers: list[TopscorerPick]
    champion: ChampionPick | None
    strengths: dict  # martj42_name -> TeamStrength (the WP5 forecast key)
    players: list[Player]
    total_standings_ev: float
    # player_id -> E[goals|GROUP] for EVERY squad player (the topscorer-share + field-topscorer input).
    player_e_goals: dict[str, float] = field(default_factory=dict)
    # martj42_name -> de-vigged P(champion) futures (the field champion-ownership + warm-start input).
    champion_futures: dict[str, float] = field(default_factory=dict)
    # The bracket-sim rating_scale used to build ``strengths`` — the heuristic 0.5 by default, or the
    # value calibrated so the sim's champion marginal matches the de-vigged futures (the contrarian
    # rich-universe sampling reads ``strengths``, so this keeps that sim market-consistent). ADR-0003.
    rating_scale: float = 0.5


def build_group_entry(
    *,
    objective: str = "ev_points",
    strict_rules: bool = True,
    champion_sims: int = 20_000,
    want_scorer_odds: bool = True,
    calibrate_champion_scale: bool = False,
) -> PipelineResult:
    """Synchronous entry point (wraps the async ingest).

    Default ``objective="ev_points"`` matches the CLI default + the "EV path = ev_points" framing: a bare
    ``build_group_entry()`` is the main EV-max entry (no field sim, ``p_win_estimate=None``). The
    contrarian objectives (``expected_rank`` / ``p_win``) run via ``contrarian.build_contrarian_entry``.

    ``calibrate_champion_scale`` (default off): when outright futures are available, scan a few
    ``rating_scale`` values and pick the one whose simulated champion marginal best matches the
    de-vigged futures (market-consistent bracket sim for the contrarian universe sampling). When off,
    the heuristic 0.5 scale is kept and the sim-vs-market divergence is merely LOGGED (so the gap is
    known without paying for the scan).
    """
    return asyncio.run(
        _build_group_entry_async(
            objective=objective,
            strict_rules=strict_rules,
            champion_sims=champion_sims,
            want_scorer_odds=want_scorer_odds,
            calibrate_champion_scale=calibrate_champion_scale,
        )
    )


async def _build_group_entry_async(
    *,
    objective: str,
    strict_rules: bool,
    champion_sims: int,
    want_scorer_odds: bool,
    calibrate_champion_scale: bool = False,
) -> PipelineResult:
    settings = get_settings()
    rules = ScoringRules.from_yaml(settings.scoring_rules_path)
    notes: list[str] = []

    # 1) INGEST (WP1) — bulk markets are h2h (3-way for soccer) + totals ONLY. Player props
    # (player_goal_scorer_anytime) are EVENT-LEVEL on The Odds API (the bulk /odds endpoint 422s on
    # them), so scorer odds are fetched per-event separately (see step 5).
    budget = OddsBudget()  # shared credit guard across the bulk + per-event scorer fetches
    cache = ParquetCache()
    bundle = await build_bundle(
        want_odds=True,
        want_players=False,  # use the committed crosswalk (data/static/players.csv), not a live re-scrape
        want_history=False,
        markets=[MarketKey.H2H, MarketKey.TOTALS],
        regions=[Region.EU],
        budget=budget,
        cache=cache,
    )
    fixtures: FixtureDraw = bundle.fixtures
    players: list[Player] = list(load_players())
    if not players:
        raise PipelineError(
            "No players in data/static/players.csv — run the squads loader/crosswalk build first."
        )
    log.info("ingest", matches=len(fixtures.matches), odds=len(bundle.odds), players=len(players))

    # 2) JOIN odds -> fixture matches (canonical labels), then build per-match grids (WP2).
    odds_by_match = join_odds_to_fixtures(fixtures, bundle.odds)
    mm = MatchModelService()
    grids: list[ScoreGrid] = []
    missing: list[str] = []
    relaxed = 0
    for m in fixtures.matches:
        snap = odds_by_match.get(m.match_id)
        try:
            grids.append(mm.grid(m, snap))
        except ReproductionError:
            # Extreme favorite: fixed-rho DC can't hit the draw within tol, but the solved (λ,μ) are
            # the best market fit — keep the sharp grid (skip the strict reproduce check). (ADR-0008.)
            dv = devig(snap, home_team=m.home.display, away_team=m.away.display)  # type: ignore[arg-type]
            lam, mu = invert_to_lambdas(dv, RHO)
            grids.append(
                build_market_grid(m.match_id, lam, mu, RHO, provenance=("market", "reproduce-relaxed"))
            )
            relaxed += 1
        except Exception as exc:  # noqa: BLE001 - report, don't silently drop
            missing.append(f"{m.match_id} ({m.home.iso3}-{m.away.iso3}): {type(exc).__name__}")
    market_grids = sum(1 for g in grids if g.source.value == "market")
    if missing:
        raise PipelineError(
            f"{len(missing)}/{len(fixtures.matches)} matches produced no grid "
            f"(no odds + no history fallback). First few: {missing[:5]}"
        )
    log.info("grids", total=len(grids), market=market_grids, reproduce_relaxed=relaxed)

    # 3) GROUP STANDINGS (WP2) per group.
    grid_by_id = {g.match_id: g for g in grids}
    standings: dict[str, GroupStandingProbs] = {}
    for group in fixtures.groups:
        group_match_ids = [m.match_id for m in fixtures.matches if m.group == group]
        sub = {mid: grid_by_id[mid] for mid in group_match_ids if mid in grid_by_id}
        standings[group] = mm.standings(group, fixtures, sub)

    # 4) SCORELINES (WP3) — coupling-aware, then total standings EV for WP6.
    scorelines: list[ScorelinePick] = ScorelineService().pick_group_stage(
        grids, fixtures, rules, standings
    )
    total_standings_ev = _standings_ev_total(fixtures, scorelines, standings, rules)

    # 5) TOPSCORERS (WP4) — per-event scorer odds (player props are event-level) grouped by team,
    # else position-aware prior. Even sparse scorer coverage floats real scorers above the prior ties.
    snaps_by_team: dict[str, list] = {}
    ev_to_m: dict[str, Match] = {}  # event id -> fixture Match (for the team-xG alignment)
    if want_scorer_odds:
        try:
            ev_to_m = event_to_match(fixtures, bundle.odds)
            scorer_snaps = await fetch_scorer_odds(
                [s.match_id for s in bundle.odds], region=Region.EU, budget=budget, cache=cache
            )
            for ss in scorer_snaps:
                m = ev_to_m.get(ss.match_id)
                if m is None:
                    continue
                snaps_by_team.setdefault(m.home.iso3, []).append(ss)
                snaps_by_team.setdefault(m.away.iso3, []).append(ss)
            n_books = sum(len(s.quotes) for s in scorer_snaps)
            notes.append(
                f"topscorers: scorer odds for {len(snaps_by_team)} teams from "
                f"{len(scorer_snaps)} events ({n_books} books)"
            )
        except Exception as exc:  # noqa: BLE001 - scorer odds are an enhancement; fall back to priors
            notes.append(f"topscorers: scorer-odds fetch failed ({type(exc).__name__}); priors used")
            log.warning("scorer_odds_failed", error=str(exc))
    if not snaps_by_team:
        notes.append("topscorers: no scorer odds -> position-aware priors (lower confidence)")
    # OPPONENT-DIFFICULTY-AWARE AGGREGATION (R8 topscorer fix): a player's anytime-scorer book exists
    # this far out only for his team's matchday-1 match, so his matched lambda prices the (often easy)
    # MD1 opponent only. The old aggregation extrapolated that single rate to all 3 group games
    # (Germany vs Curacao -> "3x Curacao"), inflating easy-opener teams. We instead pass the team's OWN
    # xG per BOOKED match (aligned to the snapshot list) + its WHOLE-group xG (from the SAME de-vigged
    # grids) into the provider, which scales each player's priced-match SHARE to the team's actual
    # 3-match goal total (accounting for the tougher MD2/MD3 opponents). When a player's priced matches
    # already span the whole group this reduces to the plain sum (no change); a no-market player falls
    # back to the prior path. ADR-0003 keeps the market the source of truth.
    team_xg_by_iso3 = team_xg_context_by_iso3(fixtures, grids, snaps_by_team, ev_to_m)
    market_provider = MarketEGoalsProvider(
        snapshots_by_team=snaps_by_team,
        group_match_count=3,
        team_xg_by_iso3=team_xg_by_iso3,
    )
    notes.append(
        f"topscorers: opponent-difficulty-aware aggregation ON "
        f"(per-player priced-match xG share scaled to full-group xG over "
        f"{len(team_xg_by_iso3)} teams)"
    )
    # CURATED PENALTY / SET-PIECE FOLD-IN (ADR-0013): for a verified national-curated penalty taker
    # with NO market scorer price, ADD an explicit penalty E[goals] so a no-market penalty-taking
    # DEF/MID can enter the slate. The provider folds ONLY the model-FALLBACK branch (a market price
    # already prices the penalty — double-count suppression, ADR-0011). The per-team penalty rate is
    # scaled by each team's attacking dominance from the SAME market grids (a team that attacks more
    # wins more penalties), so a strong attack's taker is up-weighted and a weak team's down-weighted
    # vs the flat prior (no new data; ADR-0003 keeps the market the source of truth).
    ts_settings = get_topscorers_settings()
    provider: EGoalsProvider = market_provider
    foldin_n_takers = 0
    foldin_n_teams = 0
    if ts_settings.enable_penalty_foldin:
        takers = load_penalty_takers(settings.static_dir / "penalty_takers.csv")
        team_pens = team_pen_rates(
            attack_e_goals_by_iso3(fixtures, grids),
            base=ts_settings.team_expected_pens_per_match,
            floor=ts_settings.pen_rate_scale_floor,
            cap=ts_settings.pen_rate_scale_cap,
        )
        provider = PenaltyFoldinProvider(
            market_provider,
            takers,
            n_phase_matches=3,
            settings=ts_settings,
            team_pens_by_iso3=team_pens,
        )
        foldin_n_takers = len(takers.by_player)
        foldin_n_teams = len(team_pens)
        notes.append(
            f"topscorers: curated penalty fold-in ON ({foldin_n_takers} curated takers; per-team "
            f"pen-rate scaled by attacking dominance over {foldin_n_teams} teams, base="
            f"{ts_settings.team_expected_pens_per_match})"
        )
    else:
        notes.append("topscorers: curated penalty fold-in OFF (pure market E[goals])")
    topscorers: list[TopscorerPick] = TopscorerService().pick_topscorers(
        Phase.GROUP, players, rules, e_goals_provider=provider
    )
    # How many of the SELECTED topscorers are fold-in-driven (a curated penalty add lifted a no-market
    # fallback player onto the slate). A pick is fold-in-driven when the wrapped provider's estimate
    # carries the fold-in note (only the model-FALLBACK branch is folded; market picks never are).
    foldin_driven = sum(
        1
        for p in topscorers
        if "curated penalty fold-in" in (provider.estimate(p.player, Phase.GROUP).note or "")
    )
    if ts_settings.enable_penalty_foldin:
        notes.append(f"topscorers: {foldin_driven}/{len(topscorers)} selected picks are fold-in-driven")
    # Per-player E[goals|GROUP] for EVERY squad player (not just the picked slate): the contrarian
    # engine needs the full per-team scoring-share map + the field's topscorer pick distribution.
    # Identical provider/rules as the EV slate, so it adds no new modeling input (offline, no odds).
    player_e_goals: dict[str, float] = {
        p.player_id: float(provider.estimate(p, Phase.GROUP).expected_goals) for p in players
    }

    # 6) CHAMPION — market-anchored to the de-vigged OUTRIGHT futures (ADR-0003: the market is the
    # best champion estimate). Source priority + graceful degradation (the deadline-critical entry must
    # ALWAYS assemble — WP8 spec §4):
    #   (a) de-vigged tournament-winner futures -> champion_pick_from_market   [PRIMARY]
    #   (b) WP5 Monte-Carlo champion marginal                                   [fallback: no outrights]
    #   (c) strengths-softmax market pick                                       [fallback: MC failed]
    # In ALL cases champion_futures (martj42_name -> P(champion)) is exposed as art.champion_futures
    # (the contrarian field's champion-ownership source + warm-start).
    champion: ChampionPick | None = None
    strengths = team_strengths_from_grids(fixtures, grids)  # keyed by martj42_name
    team_refs = team_refs_by_martj42(fixtures)  # martj42_name -> TeamRef
    champion_futures: dict[str, float] = {}
    champion_source = "unset"

    # (a) PRIMARY: de-vigged outright futures (cache-first, write-once; 1 credit live, 0 on a cache
    #     hit). Shares the same budget guard as the bulk/scorer fetches. Any failure (no odds yet,
    #     budget, network-disabled cache miss, schema) degrades to the MC path below — logged, never
    #     silently swallowed into a garbage champion.
    try:
        odds_by_label = await fetch_outright_futures(
            regions=[Region.EU], budget=budget, cache=cache
        )
        champion_futures = champion_futures_from_outrights(odds_by_label, fixtures)
        champion = champion_pick_from_market(champion_futures, rules, team_refs)
        champion_source = "outright_futures"
        notes.append(
            f"champion: market-anchored to de-vigged outright futures "
            f"({len(champion_futures)} teams)"
        )
    except Exception as exc:  # noqa: BLE001 - degrade to the MC path; never block the entry
        log.warning("champion_outrights_failed", error=str(exc))
        notes.append(
            f"champion: outright futures unavailable ({type(exc).__name__}) -> WP5 MC forecast"
        )
        # (b) FALLBACK: WP5 Monte-Carlo champion marginal from market-implied strengths.
        try:
            mc = MonteCarloTournament.from_config()
            forecast = mc.forecast(strengths, n_sims=champion_sims, seed=1729)
            champion = best_champion_pick_from_forecast(forecast, rules, team_refs)
            champion_futures = {k: band.p for k, band in forecast.p_champion.items()}
            champion_source = "wp5_mc"
        except Exception as exc2:  # noqa: BLE001 - never block the entry on the champion
            log.warning("champion_wp5_failed", error=str(exc2))
            # (c) FALLBACK: strengths-softmax market pick.
            try:
                ratings = {name: (s.attack - s.defence) for name, s in strengths.items()}
                top = max(ratings.values())
                exps = {k: math.exp(v - top) for k, v in ratings.items()}
                z = sum(exps.values()) or 1.0
                futures = {k: v / z for k, v in exps.items()}
                champion = champion_pick_from_market(futures, rules, team_refs)
                champion_futures = dict(futures)
                champion_source = "strengths_softmax"
                notes.append(
                    f"champion: WP5 MC also failed ({type(exc2).__name__}) -> strengths-softmax fallback"
                )
            except Exception as exc3:  # noqa: BLE001
                notes.append(
                    f"champion: outrights, WP5 and softmax all failed ({type(exc3).__name__}); unset"
                )
                log.warning("champion_fallback_failed", error=str(exc3))
    log.info("champion_source", source=champion_source, n_futures=len(champion_futures))

    # 6b) CALIBRATE the bracket-sim rating_scale to the de-vigged futures (market-consistent champion
    #     marginal for the contrarian rich-universe sampling — ADR-0003). Only meaningful when the
    #     futures are the real outright market AND the sim format matches the draw (skipped for the
    #     fallback softmax/MC sources, whose "futures" are sim-derived). When NOT calibrating we still
    #     LOG the divergence at the heuristic 0.5 so the gap is always visible. Best-effort: any failure
    #     (e.g. a synthetic test format whose teams don't match the real config) leaves the default
    #     strengths/scale untouched and is logged, never fatal.
    rating_scale = 0.5
    if champion_source == "outright_futures" and champion_futures:
        if calibrate_champion_scale:
            try:
                best_scale, kl_scores = calibrate_rating_scale(
                    fixtures, grids, champion_futures
                )
                rating_scale = best_scale
                strengths = team_strengths_from_grids(
                    fixtures, grids, rating_scale=best_scale
                )  # re-derive at the calibrated scale (contrarian sim reads this)
                notes.append(
                    f"champion: calibrated bracket rating_scale={best_scale:.2f} to futures "
                    f"(KL={kl_scores[best_scale]:.4f})"
                )
            except Exception as exc:  # noqa: BLE001 - calibration is an enhancement; keep 0.5
                log.warning("champion_calibration_failed", error=str(exc))
                notes.append(
                    f"champion: rating_scale calibration failed ({type(exc).__name__}); kept 0.5"
                )
        else:
            try:
                kl = divergence_sim_vs_market(
                    fixtures, grids, champion_futures, rating_scale=0.5
                )
                notes.append(
                    f"champion: sim(rating_scale=0.5)-vs-market champion KL={kl:.4f} "
                    "(pass calibrate_champion_scale=True to minimize)"
                )
            except Exception as exc:  # noqa: BLE001 - the divergence log is diagnostic only
                log.warning("champion_divergence_log_failed", error=str(exc))

    # 7) STRATEGY (WP6) — assemble Entry + outputs.
    outputs: StrategyOutputs = StrategyService().build_entry(
        Phase.GROUP,
        scorelines,
        topscorers,
        champion,
        rules,
        fixtures=fixtures,
        objective=objective,
        standings_ev=total_standings_ev,
        grids=grids,
    )
    return PipelineResult(
        entry=outputs.entry,
        outputs=outputs,
        grids=grids,
        standings=standings,
        odds_coverage=market_grids,
        notes=notes,
        artifacts=PipelineArtifacts(
            rules=rules,
            fixtures=fixtures,
            grids=grids,
            scorelines=scorelines,
            topscorers=topscorers,
            champion=champion,
            strengths=strengths,
            players=players,
            total_standings_ev=total_standings_ev,
            player_e_goals=player_e_goals,
            champion_futures=champion_futures,
            rating_scale=rating_scale,
        ),
    )


def _standings_ev_total(
    fixtures: FixtureDraw,
    scorelines: list[ScorelinePick],
    standings: dict[str, GroupStandingProbs],
    rules: ScoringRules,
) -> float:
    pick_by_id = {p.match_id: p for p in scorelines}
    tiebreakers = tuple(rules.standings_tiebreakers)
    total = 0.0
    for group, probs in standings.items():
        teams = [t.iso3 for t in fixtures.groups[group]]
        gmatches = [m for m in fixtures.matches if m.group == group]
        outcome: dict[tuple[str, str], tuple[int, int]] = {}
        complete = True
        for m in gmatches:
            p = pick_by_id.get(m.match_id)
            if p is None:
                complete = False
                break
            outcome[(m.home.iso3, m.away.iso3)] = (p.home_goals, p.away_goals)
        if not complete:
            continue
        try:
            order = predicted_table(teams, outcome, tiebreakers)
            total += standings_ev(order, probs, rules)
        except Exception as exc:  # noqa: BLE001
            log.warning("standings_ev_skip", group=group, error=str(exc))
    return total
