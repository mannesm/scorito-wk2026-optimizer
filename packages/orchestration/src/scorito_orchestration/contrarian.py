"""The opt-in CONTRARIAN entry path (an additional entry with a different objective). ADR-0012 / WP9.

The default ``ev_points`` objective builds the main EV-max entry (the unchanged
:func:`pipeline.build_group_entry`). ``expected_rank`` / ``p_win`` build an additional CONTRARIAN entry
here: the WP9 ``scorito_jointopt`` global joint simulation optimizer,
warm-started from the EV entry, re-ranking the high-leverage decision variables to maximize a
NON-LINEAR field-aware functional (``expected_rank`` -> ``e_prize`` / ``p_win``) over a CRN rich-universe
tournament sample.

This module is PURE GLUE — it CONSUMES (never modifies) ``scorito_jointopt`` / ``scorito_tournament`` /
``scorito_strategy``. It reuses the EV pipeline's already-computed artifacts (grids, fixtures, EV picks,
strengths, rules) so it never re-fetches odds. The contrarian ``FieldSimReport`` plugs into the EXISTING
``StrategyService.build_entry(..., field_sim=report)`` hook with ZERO strategy re-plumbing.

THE #1 RISK — CROSS-LAYER TEAM NAMING. The tournament sim / ``RichUniverse`` key teams by the FORMAT's
team token, which IS the ``martj42_name`` (``config/tournament_2026.yaml`` groups are martj42_name strings;
``strengths.team_strengths_from_grids`` keys by martj42_name; the EV champion forecast already runs on it).
The scoreline grids / fixtures key matches by ``match_id`` + ``TeamRef.iso3``. ``JointOptService`` derives
its ``fixture_orientation`` / ``group_teams`` from ``TeamRef.iso3``, so we hand it a FixtureDraw RE-KEYED so
``iso3 == martj42_name`` — every jointopt-internal team key then matches the ``RichUniverse``. We assert it
loudly (:func:`_assert_team_naming_consistent`) and fail (never fuzzy-match) on any mismatch.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import structlog
from scorito_contracts import (
    ChampionPick,
    Entry,
    FixtureDraw,
    Match,
    Phase,
    Player,
    ScoreGrid,
    ScoringRules,
    TeamRef,
    TopscorerPick,
)
from scorito_jointopt import (
    EntryCandidate,
    FieldSimReport,
    FocalInflationConfig,
    JointOptService,
    JointOptSettings,
    MixedField,
    MixedFieldConfig,
    PrizeTable,
    build_team_shares,
    candidate_to_entry,
    fixture_geometry,
)
from scorito_strategy import StrategyOutputs, StrategyService
from scorito_tournament import MonteCarloTournament, RichUniverse

from .errors import ContrarianError
from .pipeline import PipelineArtifacts, PipelineResult, build_group_entry

log = structlog.get_logger(__name__)

# Map the strategy-layer objective NAME (stamped on the Entry; "expected_rank" | "p_win") to the
# jointopt FUNCTIONAL it optimizes ("e_prize" | "p_win"). "expected_rank" maximizes E[prize] over the
# tiered table (the national-pool default, mild leverage — ADR-0012); "p_win" maximizes P(beat field)
# (the tiny-subleague regime, aggressive leverage). "ev_points" is NOT a contrarian objective (it is the
# unchanged EV pipeline) and is rejected here.
_OBJECTIVE_TO_FUNCTIONAL: dict[str, str] = {
    "expected_rank": "e_prize",
    "p_win": "p_win",
}

# A documented, PROVISIONAL default prize curve for the e_prize functional (real Scorito national tiers
# are unknown — ADR-0012 §OPEN). A steep top + a long shallow tail: winning is worth far more than a
# mid-pack finish, so the contrarian tilt is rewarded for upper-tail shaping but not winner-take-all.
DEFAULT_PRIZE_TABLE = PrizeTable(
    tiers=((1, 100_000.0), (10, 10_000.0), (100, 1_000.0), (1_000, 100.0), (10_000, 10.0)),
    payout_outside=0.0,
    tie_split="split",
)

# How many top-futures teams the champion swap-loop may choose from (the headline contrarian knob —
# ADR-0012 §"champion is the single highest-leverage knob"). The EV warm-start champion is always added.
CHAMPION_CANDIDATE_K: int = 8
# How many alternative topscorer SLATES the optimizer may swap to (each defers ONE picked topscorer to a
# high-E[goals] alternative not already in the slate — a small, bounded set so the search stays cheap).
TOPSCORER_ALT_SLATE_K: int = 6


@dataclass
class ContrarianResult:
    """The contrarian deliverable: the assembled Entry + outputs + the FieldSimReport diagnostics.

    Mirrors :class:`pipeline.PipelineResult` (so the CLI/snapshot can treat both uniformly) and adds the
    ``field_sim`` report (p_win / expected_rank / expected_prize WITH their Monte-Carlo SE + the R6
    "directional, not measured" disclaimer) and the leverage notes.
    """

    entry: Entry
    outputs: StrategyOutputs
    field_sim: FieldSimReport
    grids: list[ScoreGrid] = field(default_factory=list)
    odds_coverage: int = 0
    objective: str = "expected_rank"  # the strategy-layer objective stamped on the Entry
    functional: str = "e_prize"  # the jointopt functional optimized
    notes: list[str] = field(default_factory=list)


def _rekey_team_ref_to_martj42(t: TeamRef) -> TeamRef:
    """Return a TeamRef whose ``iso3`` is the team's ``martj42_name`` (the WP5/RichUniverse key).

    ``display`` / ``martj42_name`` are preserved so the fill-sheet still shows the real names; only the
    ``iso3`` field — the one ``fixture_geometry`` keys orientation/group_teams on — is overridden to the
    sim's team token. This is the single, explicit place the cross-layer name alignment happens.
    """
    return t.model_copy(update={"iso3": t.martj42_name})


def _martj42_keyed_draw(fixtures: FixtureDraw) -> FixtureDraw:
    """A copy of ``fixtures`` with every ``TeamRef.iso3`` set to its ``martj42_name``.

    Handed to ``JointOptService`` so its ``fixture_orientation`` / ``group_teams`` (built from
    ``TeamRef.iso3``) key by martj42_name, matching the ``RichUniverse`` the tournament sim emits.
    Match ids are UNCHANGED (so the EV warm-start candidate's match_id-keyed scorelines line up).
    """
    new_matches: list[Match] = [
        m.model_copy(
            update={
                "home": _rekey_team_ref_to_martj42(m.home),
                "away": _rekey_team_ref_to_martj42(m.away),
            }
        )
        for m in fixtures.matches
    ]
    new_groups: dict[str, tuple[TeamRef, ...]] = {
        g: tuple(_rekey_team_ref_to_martj42(t) for t in teams)
        for g, teams in fixtures.groups.items()
    }
    return FixtureDraw(matches=tuple(new_matches), groups=new_groups)


def _players_by_team_martj42(players: list[Player]) -> dict[str, list[str]]:
    """``martj42_name -> [player_id, ...]`` (the per-team scoring-share grouping key for build_team_shares).

    Keyed by martj42_name so ``team_shares`` lines up with ``RichUniverse.group_goals`` (also martj42).
    """
    out: dict[str, list[str]] = {}
    for p in players:
        out.setdefault(p.team.martj42_name, []).append(p.player_id)
    return out


def _richuniverse_team_set(universes: list[RichUniverse]) -> set[str]:
    """Every team token that appears in the rich-universe sample (the ground-truth naming domain).

    Union over the sample of each universe's ``group_goals`` keys + ``group_tables`` members — i.e. the
    sim's team tokens (martj42_name). A few universes suffice to cover all 48 teams (they all play the
    group stage every sim), but we union the whole sample to be safe.
    """
    names: set[str] = set()
    for u in universes:
        names.update(u.group_goals)
        for order in u.group_tables.values():
            names.update(order)
    return names


def _assert_team_naming_consistent(
    draw: FixtureDraw,
    phase: Phase,
    universes: list[RichUniverse],
    team_shares: Mapping[str, Mapping[str, float]],
    champion_probs: Mapping[str, float],
) -> None:
    """Fail loudly if any jointopt-input team name is absent from the RichUniverse naming domain.

    This is the orchestration analog of the universe scorer's orientation-correctness guard: a silent
    name mismatch corrupts EVERY universe score (the unordered team-pair lookup in ``universe_scorer``
    would miss). We verify the ``fixture_orientation`` team names, the ``group_teams`` names, the
    ``team_shares`` keys, and the ``champion_probs`` keys are ALL present in the rich-universe team set.
    No fuzzy match, no silent skip — a mismatch raises :class:`ContrarianError`.
    """
    if not universes:
        raise ContrarianError("team-naming check: empty universe sample.")
    sim_teams = _richuniverse_team_set(universes)

    orientation, _group_of_match, group_teams = fixture_geometry(draw, phase)
    orient_names = {name for pair in orientation.values() for name in pair}
    group_names = {name for teams in group_teams.values() for name in teams}
    share_names = set(team_shares)
    champ_names = set(champion_probs)

    def _missing(label: str, names: set[str]) -> str | None:
        bad = sorted(names - sim_teams)
        return None if not bad else f"{label}: {bad[:8]}{' …' if len(bad) > 8 else ''}"

    problems = [
        p
        for p in (
            _missing("fixture_orientation", orient_names),
            _missing("group_teams", group_names),
            _missing("team_shares", share_names),
            _missing("champion_probs", champ_names),
        )
        if p is not None
    ]
    if problems:
        raise ContrarianError(
            "Cross-layer TEAM-NAMING MISMATCH: the following jointopt-input team names are absent from "
            "the RichUniverse (sim) naming domain — a silent mismatch would corrupt every universe "
            f"score, so this is fatal. {' | '.join(problems)}. "
            f"(sim has {len(sim_teams)} teams; expected all inputs keyed by martj42_name.)"
        )
    log.info("contrarian.team_naming_ok", sim_teams=len(sim_teams))


def build_contrarian_entry(
    *,
    objective: str = "expected_rank",
    strict_rules: bool = True,
    champion_sims: int = 20_000,
    want_scorer_odds: bool = True,
    field_sims: int = 4_000,
    field_seed: int = 20260611,
    leverage: float | None = None,
    pool_profile: str = "national",
    n_opponents: int = 200,
    prize_table: PrizeTable | None = None,
    focal_config: FocalInflationConfig | None = None,
    ev_result: PipelineResult | None = None,
    simulator: MonteCarloTournament | None = None,
) -> ContrarianResult:
    """Build the additional CONTRARIAN entry by running WP9 over the EV pipeline's artifacts.

    ``objective`` is the STRATEGY-layer name stamped on the Entry — ``"expected_rank"`` (large pool;
    jointopt ``e_prize``) or ``"p_win"`` (tiny subleague; jointopt ``p_win``). ``"ev_points"`` is NOT a
    contrarian objective (use :func:`pipeline.build_group_entry`) and is rejected.

    Reuses ``ev_result`` (the EV :class:`PipelineResult`, with its artifacts) if supplied; else runs the
    EV pipeline once to obtain them (NO odds re-fetch beyond that single EV build). Steps (ADR-0012):

    (a) ``simulate_rich`` -> a CRN rich-universe tournament sample from the market-implied strengths;
    (b) build the jointopt input maps (orientation / group / shares / champion_probs / topscorer E[goals])
        all keyed by martj42_name (verified against the universe naming domain);
    (c) the EV warm-start ``EntryCandidate`` from the EV picks;
    (d) the field via ``MixedField`` (sharp near-EV-argmax majority + a focal/casual herd tail);
    (e) ``JointOptService.run(...)`` -> (contrarian ``EntryCandidate``, ``FieldSimReport``);
    (f) ``candidate_to_entry`` -> picks -> ``StrategyService.build_entry(..., field_sim=report)`` ->
        the assembled contrarian Entry (with ``p_win_estimate`` + champion ownership populated).

    ``simulator`` injects an alternative :class:`MonteCarloTournament` (offline tests pass a small
    synthetic-format simulator); production leaves it ``None`` -> the real ``from_config`` 48-team draw.
    """
    functional = _OBJECTIVE_TO_FUNCTIONAL.get(objective)
    if functional is None:
        raise ContrarianError(
            f"objective {objective!r} is not a contrarian objective. "
            f"Use one of {sorted(_OBJECTIVE_TO_FUNCTIONAL)} "
            "(for 'ev_points' use the default build_group_entry path)."
        )

    if ev_result is None:
        # The EV path itself must run with a contrarian-compatible objective; build it as ev_points so
        # the warm start is the literal EV-max entry (the additive optimum), independent of `objective`.
        ev_result = build_group_entry(
            objective="ev_points",
            strict_rules=strict_rules,
            champion_sims=champion_sims,
            want_scorer_odds=want_scorer_odds,
        )
    art = ev_result.artifacts
    if art is None:
        raise ContrarianError(
            "ev_result carries no artifacts; build it via build_group_entry (which now attaches them)."
        )
    if art.champion is None:
        raise ContrarianError(
            "the EV warm-start entry has no champion pick; the joint optimizer requires one "
            "(champion is the single highest-leverage contrarian knob)."
        )

    notes: list[str] = []
    report = _run_jointopt(
        art=art,
        functional=functional,
        objective=objective,
        field_sims=field_sims,
        field_seed=field_seed,
        leverage=leverage,
        pool_profile=pool_profile,
        n_opponents=n_opponents,
        prize_table=prize_table,
        focal_config=focal_config,
        strict_rules=strict_rules,
        simulator=simulator,
        notes=notes,
    )
    return report


def _settings_for(
    *,
    functional: str,
    pool_profile: str,
    leverage: float | None,
    n_opponents: int,
    field_seed: int,
    strict_rules: bool,
) -> JointOptSettings:
    """Build the JointOptSettings for the contrarian run (env defaults overridden by the call args)."""
    if pool_profile not in ("national", "subleague"):
        raise ContrarianError(
            f"pool_profile must be 'national' or 'subleague'; got {pool_profile!r}."
        )
    base = JointOptSettings(
        objective=functional,  # type: ignore[arg-type]  # validated by _OBJECTIVE_TO_FUNCTIONAL
        pool_profile=pool_profile,  # type: ignore[arg-type]
        n_opponents=n_opponents,
        seed=field_seed,
        strict_rules=strict_rules,
        crn=True,
    )
    if leverage is not None:
        if not 0.0 < leverage <= 1.0:
            # leverage == 0.0 is a trap: the jointopt clamp treats max_flips==0 as "no clamp" (unlimited),
            # so 0.0 would NOT mean "no deviation". A zero-deviation entry IS the EV entry — direct the
            # user there instead of silently letting the tilt run unclamped.
            raise ContrarianError(
                f"leverage must be in (0, 1]; got {leverage}. For a zero-deviation entry use the "
                "ev_points pipeline (build_group_entry) — that IS the EV-max warm start."
            )
        # Override BOTH clamps so the requested cap is honoured for the active pool profile.
        base = base.model_copy(
            update={"leverage_cap_national": leverage, "leverage_cap_subleague": leverage}
        )
    return base


def build_champion_candidates(
    art: PipelineArtifacts, *, k: int = CHAMPION_CANDIDATE_K
) -> list[ChampionPick]:
    """The champion swap set: the top-``k`` teams by de-vigged futures + the EV warm-start champion.

    Each is a real :class:`ChampionPick` carrying the REAL ``TeamRef`` (the universe scorer matches the
    champion on ``{iso3, display, martj42_name}``, so no rekey is needed for the candidate). ``p_champion``
    / ``expected_points`` are stamped from the futures × ``champion_bonus`` (the verified bonus VALUE,
    never hardcoded). The EV champion is included verbatim so the warm start is a no-op in the swap loop;
    the optimizer then deviates onto a less-owned, high-leverage alternative ONLY when the field + tail
    justify it (within the leverage clamp). This is the headline contrarian knob (ADR-0012).
    """
    rules: ScoringRules = art.rules
    bonus = rules.champion_bonus.value
    futures = art.champion_futures
    if not futures:
        raise ContrarianError("build_champion_candidates: no champion futures in artifacts.")
    # Real TeamRef per martj42_name (the futures key); fall back to a minimal ref if a futures team is
    # somehow absent from the draw (should not happen — the strengths cover every draw team).
    team_refs = {
        t.martj42_name: t for teams in art.fixtures.groups.values() for t in teams
    }
    top_keys = sorted(futures, key=lambda kk: futures[kk], reverse=True)[: max(0, k)]

    picks: list[ChampionPick] = []
    seen: set[str] = set()
    if art.champion is not None:  # the EV warm start — always a candidate (no-op start)
        picks.append(art.champion)
        seen.add(art.champion.team.martj42_name)
    for key in top_keys:
        if key in seen:
            continue
        ref = team_refs.get(key)
        if ref is None:
            continue  # a futures key not in the draw (defensive; strengths cover all draw teams)
        p = float(futures[key])
        picks.append(
            ChampionPick(
                team=ref, p_champion=p, expected_points=p * bonus, ownership_estimate=None
            )
        )
        seen.add(key)
    return picks


def build_topscorer_candidate_slates(
    art: PipelineArtifacts, *, k: int = TOPSCORER_ALT_SLATE_K
) -> list[tuple[TopscorerPick, ...]]:
    """Alternative topscorer SLATES: each defers the LOWEST-E[goals] picked topscorer to a high-E[goals]
    alternative not already in the slate.

    The optimizer swaps the whole slate (jointopt counts a slate change as ONE distinct flip). We keep the
    set small + bounded (``k`` alternatives) and only ever swap out the weakest current pick, so the search
    stays cheap and the slate never drops below the EV picks except at one position. A swapped-in player
    carries its real E[goals] and a per-goal-based ``expected_points`` (the position multiplier × E[goals]
    × per-goal value is re-derived by the strategy assembler on re-assembly, so the value here is
    advisory). Marketless / degenerate pools (no spare high-E[goals] players) yield no alternatives.
    """
    rules: ScoringRules = art.rules
    e_goals = art.player_e_goals
    if not art.topscorers or not e_goals:
        return []
    picked_ids = {tp.player.player_id for tp in art.topscorers}
    players_by_id = {p.player_id: p for p in art.players}

    # The weakest current pick (by E[goals]) is the swap-out target.
    def pick_e(tp: TopscorerPick) -> float:
        return float(e_goals.get(tp.player.player_id, tp.expected_goals))

    weakest = min(art.topscorers, key=pick_e)

    # High-E[goals] players not already picked, best first.
    alts = sorted(
        (pid for pid in e_goals if pid not in picked_ids and pid in players_by_id),
        key=lambda pid: e_goals[pid],
        reverse=True,
    )[: max(0, k)]

    per_goal = None
    slates: list[tuple[TopscorerPick, ...]] = []
    base = [tp for tp in art.topscorers if tp.player.player_id != weakest.player.player_id]
    for pid in alts:
        player = players_by_id[pid]
        per_goal = rules.per_goal_points(Phase.GROUP, player.position)
        eg = float(e_goals[pid])
        swap_in = TopscorerPick(
            phase=Phase.GROUP,
            player=player,
            expected_goals=eg,
            expected_points=per_goal * eg,  # advisory; strategy re-derives on assembly
        )
        slates.append(tuple([*base, swap_in]))
    return slates


def _run_jointopt(
    *,
    art: PipelineArtifacts,
    functional: str,
    objective: str,
    field_sims: int,
    field_seed: int,
    leverage: float | None,
    pool_profile: str,
    n_opponents: int,
    prize_table: PrizeTable | None,
    focal_config: FocalInflationConfig | None,
    strict_rules: bool,
    simulator: MonteCarloTournament | None,
    notes: list[str],
) -> ContrarianResult:
    """The offline jointopt core: simulate_rich -> input maps -> field -> optimize -> assemble."""
    rules: ScoringRules = art.rules
    phase = Phase.GROUP

    if not art.strengths:
        raise ContrarianError("no team strengths in artifacts; cannot run simulate_rich.")
    if not art.champion_futures:
        raise ContrarianError("no champion futures in artifacts; the field needs champion ownership.")

    # (a) Rich-universe CRN sample from the market-implied strengths (the same strengths the EV champion
    #     forecast ran on; rho is the project's fixed global rho). Materialize the list (the optimizer
    #     scores candidates over the IDENTICAL sample repeatedly — CRN). ``from_config`` is OFFLINE (it
    #     reads config/tournament_2026.yaml); tests inject a synthetic ``simulator`` to stay tiny.
    mc = simulator or MonteCarloTournament.from_config(scoring_rules=rules, rho=-0.13)
    universes = list(
        mc.simulate_rich(art.strengths, n_sims=field_sims, seed=field_seed, crn=True)
    )
    if not universes:
        raise ContrarianError("simulate_rich produced no universes.")

    # (b) jointopt input maps, ALL keyed by martj42_name (the RichUniverse domain).
    draw_m = _martj42_keyed_draw(art.fixtures)
    players_by_team = _players_by_team_martj42(art.players)
    if not art.player_e_goals:
        raise ContrarianError("no per-player E[goals] in artifacts; cannot build scoring shares.")
    team_shares = build_team_shares(art.player_e_goals, players_by_team)
    champion_probs: dict[str, float] = dict(art.champion_futures)  # martj42_name -> P(champion)
    topscorer_e_goals: dict[str, float] = dict(art.player_e_goals)  # player_id -> E[goals]

    # THE consistency gate (fail loudly on any cross-layer name mismatch — no fuzzy match).
    _assert_team_naming_consistent(draw_m, phase, universes, team_shares, champion_probs)

    # (c) the EV warm start.
    ev_entry = ev_entry_to_candidate(art)

    # (d) the field (market-derived focal inflation; conservative defaults). Embed the real Player /
    #     TeamRef objects (keyed by martj42_name to match the universe) so sampled opponents carry them.
    team_refs_m = {
        t.martj42_name: _rekey_team_ref_to_martj42(t)
        for teams in art.fixtures.groups.values()
        for t in teams
    }
    players_by_key = {p.player_id: p for p in art.players}
    # REALISTIC field (ADR-0013): a sharp near-EV-argmax majority + a focal/casual herd tail. A pure
    # focal field is implausibly easy (p_win was ~0.5 vs 80 drawn opponents); the sharp core drives the
    # standalone p_win toward ~0 (you essentially never beat ALL sharp entrants in a 1M pool), which is
    # exactly why the national objective is e_prize/expected_rank, not p_win. focal_config tunes the tail.
    field = MixedField(
        rules,
        MixedFieldConfig(focal=focal_config or FocalInflationConfig()),
        players_by_key=players_by_key,
        team_refs=team_refs_m,
        phase=phase,
    )

    # (e) run the optimizer.
    settings = _settings_for(
        functional=functional,
        pool_profile=pool_profile,
        leverage=leverage,
        n_opponents=n_opponents,
        field_seed=field_seed,
        strict_rules=strict_rules,
    )
    table = prize_table if prize_table is not None else (
        DEFAULT_PRIZE_TABLE if functional == "e_prize" else None
    )
    # The high-leverage swap sets: champion (the headline knob, ADR-0012) + alternative topscorer slates.
    # Without these the optimizer can ONLY move scorelines and the EV champion/topscorers stay pinned —
    # exactly the inert-lever bug. The leverage clamp still counts champion/slate as ONE distinct flip each.
    champion_candidates = build_champion_candidates(art)
    topscorer_candidates = build_topscorer_candidate_slates(art)
    svc = JointOptService(settings)
    best, report = svc.run(
        ev_entry,
        universes=universes,
        rules=rules,
        draw=draw_m,
        grids=art.grids,
        team_shares=team_shares,
        field_model=field,
        champion_probs=champion_probs,
        topscorer_e_goals=topscorer_e_goals,
        champion_candidates=champion_candidates,
        topscorer_candidates=topscorer_candidates,
        prize_table=table,
    )
    notes.append(
        f"contrarian: champion_candidates={len(champion_candidates)} "
        f"topscorer_alt_slates={len(topscorer_candidates)}"
    )

    notes.append(
        f"contrarian: functional={functional} pool={pool_profile} "
        f"field_sims={field_sims} n_opponents={settings.n_opponents} "
        f"leverage_cap={settings.leverage_cap():.2f}"
    )
    notes.append(report.disclaimer)
    notes.extend(report.leverage_notes)

    # The field's champion-ownership map (tilted), for ChampionPick.ownership_estimate.
    ownership_by_team = field.champion_ownership(champion_probs)

    # (f) materialize the optimized candidate -> picks -> assemble via the EXISTING strategy hook.
    outputs = _assemble_contrarian(best, art, report, objective, ownership_by_team)

    log.info(
        "contrarian.built",
        objective=objective,
        functional=functional,
        p_win=round(report.p_win, 6),
        expected_rank=round(report.expected_rank, 2),
        expected_prize=round(report.expected_prize, 2),
        n_universes=report.n_universes,
        n_opponents=report.n_opponents,
    )
    return ContrarianResult(
        entry=outputs.entry,
        outputs=outputs,
        field_sim=report,
        grids=list(art.grids),
        odds_coverage=_market_grid_count(art),
        objective=objective,
        functional=functional,
        notes=notes,
    )


def _market_grid_count(art: PipelineArtifacts) -> int:
    return sum(1 for g in art.grids if g.source.value == "market")


def ev_entry_to_candidate(art: PipelineArtifacts) -> EntryCandidate:
    """Project the EV pick lists into the jointopt warm-start :class:`EntryCandidate`.

    Builds an ``Entry`` from the EV scorelines/topscorers/champion (the loss-free projection
    ``EntryCandidate.from_entry`` consumes). The champion ``TeamRef`` carries iso3/display/martj42_name
    so the universe scorer matches the realized champion robustly (no re-keying needed for the candidate).
    """
    if art.champion is None:  # pragma: no cover - guarded by the caller
        raise ContrarianError("cannot build the warm start: the EV entry has no champion.")
    from datetime import UTC, datetime

    ev_entry = Entry(
        created_utc=datetime.now(UTC),
        phase=Phase.GROUP,
        scorelines=tuple(art.scorelines),
        topscorers=tuple(art.topscorers),
        champion=art.champion,
        objective="ev_points",
    )
    return EntryCandidate.from_entry(ev_entry)


def _assemble_contrarian(
    best: EntryCandidate,
    art: PipelineArtifacts,
    report: FieldSimReport,
    objective: str,
    ownership_by_team: Mapping[str, float],
) -> StrategyOutputs:
    """Materialize the optimized candidate and assemble it via the EXISTING StrategyService hook.

    The contrarian re-rank already happened in jointopt; strategy just stamps it (no new strategy path).
    The ``field_sim=report`` routes through ``ObjectiveContext.field_sim`` so ``p_win_estimate`` +
    champion ``ownership_estimate`` flow onto the Entry unchanged.
    """
    rules: ScoringRules = art.rules
    # Per-match EV (from the EV picks) to stamp on the contrarian scorelines for the fill-sheet/sanity.
    ev_by_match = {s.match_id: s.expected_points for s in art.scorelines}
    # The field's champion-ownership for the chosen champion (-> ChampionPick.ownership_estimate). The
    # ownership map is keyed by the champion_probs keys (martj42_name); match the picked champion on it.
    ownership = ownership_by_team.get(best.champion.team.martj42_name)

    contrarian_entry: Entry = candidate_to_entry(
        best,
        rules=rules,
        objective=objective,
        p_win_estimate=report.p_win,
        ownership_estimate=ownership,
        ev_by_match=ev_by_match,
    )

    # Re-assemble through the strategy service so the fill-sheet + sanity panel + validated hash + the
    # p_win stamping all come from the SAME code path the EV entry uses (no divergent assembly).
    scorelines = list(contrarian_entry.scorelines)
    topscorers = list(contrarian_entry.topscorers)
    champion: ChampionPick | None = contrarian_entry.champion
    if champion is None:  # pragma: no cover - candidate always has a champion
        raise ContrarianError("contrarian candidate produced no champion pick.")

    return StrategyService().build_entry(
        Phase.GROUP,
        scorelines,
        topscorers,
        champion,
        rules,
        fixtures=art.fixtures,
        objective=objective,
        standings_ev=art.total_standings_ev,
        grids=list(art.grids),
        field_sim=report,
    )
