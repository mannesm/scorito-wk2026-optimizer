"""Knockout-round (R32..FINAL) entry builder.

Mirrors :func:`pipeline.build_group_entry` but for a single-elimination round:

  * the BRACKET comes straight from the live odds events (once a round's matchups are set, the
    bookmakers post exactly those matches) — no FixtureDraw / no martj42 KO parser needed;
  * NO group standings (knockout matches are independent — Stage-1 scoreline argmax only);
  * the CHAMPION is locked at the group deadline, so the entry carries ``champion=None`` (never
    re-picked or re-scored — the 250 bonus is a one-time tournament award);
  * grids are extended to AFTER EXTRA TIME (verified ``ko_score_basis``) for the scoreline EV;
  * topscorer ``E[matches]`` is 1.0 (each team plays exactly one match in the round), the scorer
    E[goals] is a median across many books (deepened over EU+UK+US+AU), and an optional out-list
    excludes injured/suspended players (KO has no replacement for a removed pick).

Odds are cache-first + write-once (ADR-0006); a re-run for the same round is $0.
"""

from __future__ import annotations

import asyncio
import statistics

import structlog
from scorito_contracts import (
    FixtureDraw,
    GridSource,
    MarketKey,
    Match,
    OddsQuote,
    OddsSnapshot,
    Phase,
    Region,
    ScoreGrid,
    ScoringRules,
    TeamRef,
    get_settings,
    load_players,
    resolve_team,
)
from scorito_data import OddsBudget, ParquetCache, fetch_odds, fetch_scorer_odds
from scorito_match_model import MatchModelService, to_after_extra_time
from scorito_scorelines import ScorelineService
from scorito_strategy import StrategyService, get_strategy_settings
from scorito_topscorers import MarketEGoalsProvider, TopscorerService, get_topscorers_settings

from .errors import PipelineError
from .pipeline import PipelineResult
from .strengths import team_xg_context_by_iso3

log = structlog.get_logger(__name__)

KO_PHASES: frozenset[Phase] = frozenset({Phase.R32, Phase.R16, Phase.QF, Phase.SF, Phase.FINAL})
DEFAULT_REGIONS: tuple[Region, ...] = (Region.EU, Region.UK, Region.US, Region.AU)

# The WC2026 knockout bracket has a KNOWN fixture count per round. Unlike GROUP (anchored to the
# hardcoded 72), the KO bracket is built from the live odds feed, so we anchor it to this count to
# refuse an under-filled (missing match) or over-filled (stray/wrong-round event) entry.
KO_MATCH_COUNT: dict[Phase, int] = {
    Phase.R32: 16,
    Phase.R16: 8,
    Phase.QF: 4,
    Phase.SF: 2,
    Phase.FINAL: 1,
}


def _ko_team(api_name: str) -> TeamRef:
    """API spelling -> TeamRef with ``display`` = the API name (so de-vig orientation matches the
    h2h outcome labels) but the CANONICAL ``iso3`` (so squad / xG keys line up). resolve_team tolerates
    the "&"/"and" spelling gap."""
    t = resolve_team(api_name)
    return TeamRef(iso3=t.iso3, display=api_name, martj42_name=t.martj42_name, elo_name=t.elo_name)


def _consensus_quotes(quotes: list[OddsQuote]) -> list[OddsQuote]:
    """Collapse per-book h2h + totals quotes into MEDIAN consensus quotes (sturdier than one book).

    One consensus ``h2h`` quote (median price per outcome label) + one consensus ``totals`` quote per
    distinct line (median Over/Under). The de-vig then reads this single consensus book.
    """
    h2h: dict[str, list[float]] = {}
    totals: dict[float, dict[str, list[float]]] = {}
    for q in quotes:
        if q.market == MarketKey.H2H.value:
            for label, price in q.outcomes.items():
                h2h.setdefault(label, []).append(price)
        elif q.market == MarketKey.TOTALS.value and q.point is not None:
            line = totals.setdefault(float(q.point), {})
            for label, price in q.outcomes.items():
                line.setdefault(label, []).append(price)
    out: list[OddsQuote] = []
    if h2h:
        out.append(
            OddsQuote(
                market=MarketKey.H2H.value,
                bookmaker="consensus",
                outcomes={k: statistics.median(v) for k, v in h2h.items()},
            )
        )
    for line, sides in totals.items():
        if "Over" in sides and "Under" in sides:
            out.append(
                OddsQuote(
                    market=MarketKey.TOTALS.value,
                    bookmaker="consensus",
                    point=line,
                    outcomes={
                        "Over": statistics.median(sides["Over"]),
                        "Under": statistics.median(sides["Under"]),
                    },
                )
            )
    return out


async def _fetch_pooled_odds(
    regions: tuple[Region, ...], budget: OddsBudget, cache: ParquetCache
) -> tuple[dict[str, OddsSnapshot], dict[str, OddsSnapshot]]:
    """Fetch h2h/totals + anytime-scorer across ``regions`` and pool every book per event.

    Returns ``(bulk_by_event, scorer_by_event)`` keyed by event id. ``bulk`` snapshots carry the
    event metadata (home/away/kickoff) + a consensus h2h/totals book; ``scorer`` snapshots carry one
    quote per book (the topscorer provider medians them).
    """
    bulk_quotes: dict[str, list[OddsQuote]] = {}
    meta: dict[str, OddsSnapshot] = {}
    for region in regions:
        for s in await fetch_odds(
            markets=[MarketKey.H2H, MarketKey.TOTALS], regions=[region], budget=budget, cache=cache
        ):
            bulk_quotes.setdefault(s.match_id, []).extend(s.quotes)
            meta.setdefault(s.match_id, s)

    event_ids = list(meta)
    scorer_quotes: dict[str, list[OddsQuote]] = {}
    for region in regions:
        for s in await fetch_scorer_odds(event_ids, region=region, budget=budget, cache=cache):
            scorer_quotes.setdefault(s.match_id, []).extend(s.quotes)

    bulk_by_event: dict[str, OddsSnapshot] = {}
    for eid, m in meta.items():
        bulk_by_event[eid] = OddsSnapshot(
            match_id=eid,
            pulled_at_utc=m.pulled_at_utc,
            region="pooled",
            quotes=tuple(_consensus_quotes(bulk_quotes[eid])),
            home_team=m.home_team,
            away_team=m.away_team,
            commence_time=m.commence_time,
        )
    scorer_by_event: dict[str, OddsSnapshot] = {
        eid: OddsSnapshot(
            match_id=eid, pulled_at_utc=meta[eid].pulled_at_utc, region="pooled",
            quotes=tuple(scorer_quotes.get(eid, ())),
        )
        for eid in event_ids
    }
    return bulk_by_event, scorer_by_event


def build_knockout_entry(
    phase: Phase,
    *,
    regions: tuple[Region, ...] = DEFAULT_REGIONS,
    strict_rules: bool = True,
    objective: str = "ev_points",
    exclude_player_ids: tuple[str, ...] = (),
) -> PipelineResult:
    """Build a knockout-round entry (scorelines + topscorers; champion locked, carried as None).

    ``exclude_player_ids`` is the injury/suspension out-list (KO has no replacement). Synchronous
    wrapper over the async ingest, matching :func:`pipeline.build_group_entry`.
    """
    if phase not in KO_PHASES:
        raise PipelineError(
            f"build_knockout_entry is for knockout phases {sorted(p.value for p in KO_PHASES)}, "
            f"got {phase.value} (use build_group_entry for GROUP)."
        )
    return asyncio.run(
        _build_knockout_entry_async(
            phase,
            regions=regions,
            strict_rules=strict_rules,
            objective=objective,
            exclude_player_ids=exclude_player_ids,
        )
    )


async def _build_knockout_entry_async(
    phase: Phase,
    *,
    regions: tuple[Region, ...],
    strict_rules: bool,
    objective: str,
    exclude_player_ids: tuple[str, ...],
) -> PipelineResult:
    rules = ScoringRules.from_yaml(get_settings().scoring_rules_path)
    cache = ParquetCache()
    budget = OddsBudget()

    bulk_by_event, scorer_by_event = await _fetch_pooled_odds(regions, budget, cache)
    if not bulk_by_event:
        raise PipelineError(
            f"No live odds events found for {phase.value} (is the round posted yet?). "
            "No bracket can be built."
        )

    # 1) bracket + matches straight from the odds events (every KO fixture needs a pick).
    #    neutral=True is a placeholder: the grid is built purely from de-vigged market odds (which
    #    already price any venue edge, ADR-0011) and nothing downstream reads Match.neutral here, so a
    #    host-nation KO "home" game is harmless to leave neutral. Revisit if neutral is ever consumed.
    matches: list[Match] = []
    dropped: list[str] = []
    for eid, snap in bulk_by_event.items():
        if not (snap.home_team and snap.away_team and snap.commence_time):
            dropped.append(eid)
            continue
        matches.append(
            Match(
                match_id=eid, phase=phase, group=None,
                home=_ko_team(snap.home_team), away=_ko_team(snap.away_team),
                kickoff_utc=snap.commence_time, neutral=True, venue=None,
            )
        )
    matches.sort(key=lambda m: (m.kickoff_utc, m.match_id))

    # Completeness guard: the round has a KNOWN fixture count. The KO bracket is data-driven (from the
    # feed), so an incomplete feed (missing a match) or a stray/wrong-round event would otherwise build
    # a wrong-sized entry that self-consistently passes assemble's per-fixture check. Refuse loudly —
    # a missing KO pick scores 0, and there is no replacement (operational.removed_player_no_replacement).
    expected = KO_MATCH_COUNT[phase]
    if len(matches) != expected:
        found = sorted(f"{m.home.display} v {m.away.display}" for m in matches)
        raise PipelineError(
            f"{phase.value} bracket has {len(matches)} usable matches, expected {expected} "
            f"(WC2026 {phase.value} has {expected} fixtures). Dropped {len(dropped)} event(s) missing "
            f"team/kickoff meta: {dropped[:5]}. Found: {found}. Refusing an under/over-filled entry — "
            "re-pull odds or check the round is fully posted (and not mixed with another round)."
        )
    fixtures = FixtureDraw(matches=tuple(matches), groups={})

    # 2) grids: 90' market grid -> after-extra-time recorded-score grid (verified ko_score_basis).
    mm = MatchModelService()
    grids_90: list[ScoreGrid] = [mm.grid(m, bulk_by_event[m.match_id]) for m in matches]
    grids_ko: list[ScoreGrid] = [to_after_extra_time(g) for g in grids_90]
    coverage = sum(1 for g in grids_90 if g.source is GridSource.MARKET)

    # 3) topscorers: E[matches]=1.0 per team; opponent-difficulty xG context off the 90' grids
    #    (aligned to the scorer market's 90' basis); median scorer aggregation; out-list excluded.
    snapshots_by_team: dict[str, list[OddsSnapshot]] = {}
    for m in matches:
        ss = scorer_by_event.get(m.match_id)
        if ss is None:
            continue
        snapshots_by_team.setdefault(m.home.iso3, []).append(ss)
        snapshots_by_team.setdefault(m.away.iso3, []).append(ss)
    e2m = {m.match_id: m for m in matches}
    ctx = team_xg_context_by_iso3(fixtures, grids_90, snapshots_by_team, e2m)
    advancement = {iso: 1.0 for m in matches for iso in (m.home.iso3, m.away.iso3)}

    provider = MarketEGoalsProvider(
        snapshots_by_team=snapshots_by_team, advancement_weights=advancement, team_xg_by_iso3=ctx
    )
    ts_settings = get_topscorers_settings()
    if exclude_player_ids:
        ts_settings = ts_settings.model_copy(update={"exclude_player_ids": tuple(exclude_player_ids)})
    ko_teams = set(advancement)
    candidates = [p for p in load_players() if p.team.iso3 in ko_teams]
    topscorers = TopscorerService(settings=ts_settings).pick_topscorers(
        phase, candidates, rules, e_goals_provider=provider
    )

    # 4) scorelines: per-match EV argmax on the after-ET grids (no standings coupling).
    scorelines = ScorelineService().pick_scorelines(grids_ko, phase=phase, rules=rules)

    # 5) assemble (champion=None — locked at group; carried forward, never re-scored).
    strategy = StrategyService(
        settings=get_strategy_settings().model_copy(update={"strict_rules": strict_rules})
    )
    outputs = strategy.build_entry(
        phase, scorelines, topscorers, None, rules,
        fixtures=fixtures, objective=objective, grids=grids_ko,
    )

    notes = [
        f"knockout {phase.value}: {len(matches)} matches, after-extra-time grids, champion locked "
        f"(carried as None)",
        f"odds pooled over regions {[r.value for r in regions]}; market grids {coverage}/{len(matches)}",
    ]
    if exclude_player_ids:
        notes.append(f"out-list excluded {len(exclude_player_ids)} player(s): {list(exclude_player_ids)}")

    log.info(
        "knockout.build_entry_done",
        phase=phase.value, matches=len(matches), market_grids=coverage,
        topscorers=[(t.player.display, round(t.expected_points, 1)) for t in topscorers],
    )
    return PipelineResult(
        entry=outputs.entry, outputs=outputs, grids=grids_ko, standings={},
        odds_coverage=coverage, notes=notes,
    )
