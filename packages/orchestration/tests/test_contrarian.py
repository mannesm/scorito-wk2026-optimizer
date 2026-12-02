"""Offline tests for the contrarian additional-entry glue: EV candidate -> jointopt -> contrarian Entry.

Fully offline + deterministic. Builds a SMALL synthetic tournament (the tournament conftest's "A1".."L4"
format) that the REAL ``MonteCarloTournament.simulate_rich`` runs, plus a matching ``PipelineArtifacts``
whose grids / fixtures / EV picks / strengths / players line up, and injects that simulator so the
contrarian path runs end-to-end WITHOUT the real 48-team format or any odds fetch.

Covers (the integration contract for WP9 wiring):
  * objective=expected_rank / p_win build a valid contrarian Entry (72 scorelines, fill-sheet round-trips);
  * objective=ev_points is NOT a contrarian objective -> rejected (the EV pipeline owns it);
  * a zero-leverage contrarian run is a FIXED POINT on the EV warm-start picks (EV-recovery anchor);
  * FieldSimReport.p_win flows to Entry.p_win_estimate (the existing strategy hook, no re-plumbing);
  * the cross-layer TEAM-NAMING consistency assertion fires loudly on a deliberate name mismatch.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
from scorito_contracts import (
    ChampionPick,
    FixtureDraw,
    GridSource,
    Match,
    Phase,
    Player,
    Position,
    ScoreGrid,
    ScorelinePick,
    ScoringRules,
    TeamRef,
    TopscorerPick,
    get_settings,
)
from scorito_orchestration.contrarian import (
    ContrarianError,
    ContrarianResult,
    build_contrarian_entry,
)
from scorito_orchestration.pipeline import PipelineArtifacts, PipelineResult
from scorito_strategy import StrategyOutputs
from scorito_tournament import MonteCarloTournament, TeamStrength
from scorito_tournament.format_2026 import (
    GROUP_LETTERS,
    GROUP_SIZE,
    ThirdsSlotting,
    TournamentFormat,
    _default_r32_slots,
)

VERIFIED_TIEBREAKERS: tuple[str, ...] = (
    "h2h_points",
    "h2h_goal_difference",
    "h2h_goals_scored",
    "reapply_h2h_among_still_tied",
    "overall_goal_difference",
    "overall_goals_scored",
    "fifa_ranking",
)
SEED = 20260611
FIELD_SIMS = 300  # tiny CRN sample: enough to exercise the glue, fast enough for CI.


# --------------------------------------------------------------------------- the synthetic substrate


@pytest.fixture(scope="module")
def rules() -> ScoringRules:
    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


@pytest.fixture(scope="module")
def fmt() -> TournamentFormat:
    """48 synthetic teams 'A1'..'L4' (the sim team token == martj42_name == iso3 == display here)."""
    groups = {letter: tuple(f"{letter}{i}" for i in range(1, GROUP_SIZE + 1)) for letter in GROUP_LETTERS}
    return TournamentFormat(
        groups=groups,
        hosts={},
        deadline_utc="2026-06-11T19:00:00+00:00",
        r32_slots=_default_r32_slots(),
        thirds_slotting=ThirdsSlotting(
            slot_group_letters=tuple(GROUP_LETTERS[:8]), table={}, provisional=True
        ),
    )


@pytest.fixture(scope="module")
def simulator(fmt: TournamentFormat) -> MonteCarloTournament:
    """A synthetic-format MonteCarloTournament (rho = the project's fixed global rho)."""
    return MonteCarloTournament(fmt, VERIFIED_TIEBREAKERS, rho=-0.13)


@pytest.fixture(scope="module")
def strengths(fmt: TournamentFormat) -> dict[str, TeamStrength]:
    """Graded strengths so the champion distribution is non-uniform (A1 the clear favourite)."""
    out: dict[str, TeamStrength] = {t: TeamStrength.from_rating(0.0, sigma=0.18) for t in fmt.all_teams()}
    out["A1"] = TeamStrength.from_rating(2.0, sigma=0.18)
    out["B1"] = TeamStrength.from_rating(1.2, sigma=0.18)
    return out


def _ref(name: str) -> TeamRef:
    # In this synthetic format iso3 == martj42_name == the sim team token, so the EV draw and the
    # martj42-rekeyed draw coincide (lets us reuse one draw and still exercise the consistency gate).
    return TeamRef(iso3=name, display=name, martj42_name=name)


def _pois(k: int, lam: float) -> float:
    from math import exp, factorial

    return exp(-lam) * lam**k / factorial(k)


def _grid(match_id: str, lam_h: float, lam_a: float) -> ScoreGrid:
    max_g = 3
    cells = np.zeros((max_g + 1, max_g + 1))
    for h in range(max_g + 1):
        for a in range(max_g + 1):
            cells[h, a] = _pois(h, lam_h) * _pois(a, lam_a)
    cells = cells / cells.sum()
    matrix = tuple(tuple(float(x) for x in row) for row in cells)
    return ScoreGrid(
        match_id=match_id, max_goals=max_g, matrix=matrix, lambda_home=lam_h,
        lambda_away=lam_a, rho=-0.13, source=GridSource.MARKET,
    )


@pytest.fixture(scope="module")
def draw(fmt: TournamentFormat) -> FixtureDraw:
    matches: list[Match] = []
    groups: dict[str, tuple[TeamRef, ...]] = {}
    base = datetime(2026, 6, 12, 12, 0, tzinfo=UTC)
    for gi, letter in enumerate(GROUP_LETTERS):
        gteams = list(fmt.groups[letter])
        groups[letter] = tuple(_ref(t) for t in gteams)
        mi = 0
        for i in range(GROUP_SIZE):
            for j in range(i + 1, GROUP_SIZE):
                matches.append(
                    Match(
                        match_id=f"G{letter}M{mi}",
                        phase=Phase.GROUP,
                        group=letter,
                        home=_ref(gteams[i]),
                        away=_ref(gteams[j]),
                        kickoff_utc=base.replace(hour=12 + (gi + mi) % 12),
                        neutral=True,
                    )
                )
                mi += 1
    return FixtureDraw(matches=tuple(matches), groups=groups)


@pytest.fixture(scope="module")
def grids(draw: FixtureDraw) -> list[ScoreGrid]:
    out: list[ScoreGrid] = []
    for m in draw.matches:
        lam_h, lam_a = 1.3, 1.3
        if m.home.iso3 in ("A1", "B1"):
            lam_h, lam_a = 1.9, 0.9
        elif m.away.iso3 in ("A1", "B1"):
            lam_h, lam_a = 0.9, 1.9
        out.append(_grid(m.match_id, lam_h, lam_a))
    return out


@pytest.fixture(scope="module")
def players(fmt: TournamentFormat) -> list[Player]:
    """Two players per team (an ATT p1 carrying most goals + a MID p2)."""
    out: list[Player] = []
    for t in fmt.all_teams():
        out.append(Player(player_id=f"{t}_p1", display=f"{t}_p1", team=_ref(t), position=Position.ATT))
        out.append(Player(player_id=f"{t}_p2", display=f"{t}_p2", team=_ref(t), position=Position.MID))
    return out


@pytest.fixture(scope="module")
def player_e_goals(players: list[Player]) -> dict[str, float]:
    out: dict[str, float] = {}
    for p in players:
        out[p.player_id] = 0.7 if p.player_id.endswith("_p1") else 0.3
    return out


@pytest.fixture(scope="module")
def champion_futures(strengths: dict[str, TeamStrength]) -> dict[str, float]:
    base = {t: 1.0 for t in strengths}
    base["A1"] = 18.0
    base["B1"] = 9.0
    z = sum(base.values())
    return {t: v / z for t, v in base.items()}


def _ev_scorelines(grids: list[ScoreGrid], rules: ScoringRules) -> list[ScorelinePick]:
    from scorito_scorelines import expected_points, rank_surface

    picks: list[ScorelinePick] = []
    for g in grids:
        surface = expected_points(g, Phase.GROUP, rules)
        h, a, ev = rank_surface(surface)[0]
        picks.append(
            ScorelinePick(match_id=g.match_id, home_goals=h, away_goals=a, expected_points=ev)
        )
    return picks


@pytest.fixture(scope="module")
def artifacts(
    rules: ScoringRules,
    draw: FixtureDraw,
    grids: list[ScoreGrid],
    players: list[Player],
    player_e_goals: dict[str, float],
    champion_futures: dict[str, float],
    strengths: dict[str, TeamStrength],
) -> PipelineArtifacts:
    scorelines = _ev_scorelines(grids, rules)
    fav_teams = ["A1", "B1", "A2", "B2", "C1", "D1"]  # 6 group topscorers (the verified count)
    topscorers = [
        TopscorerPick(
            phase=Phase.GROUP,
            player=Player(player_id=f"{t}_p1", display=f"{t}_p1", team=_ref(t), position=Position.ATT),
            expected_goals=1.0,
            expected_points=8.0,
        )
        for t in fav_teams
    ]
    champion = ChampionPick(
        team=_ref("A1"), p_champion=0.2, expected_points=50.0, ownership_estimate=None
    )
    return PipelineArtifacts(
        rules=rules,
        fixtures=draw,
        grids=grids,
        scorelines=scorelines,
        topscorers=topscorers,
        champion=champion,
        strengths=strengths,
        players=players,
        total_standings_ev=120.0,
        player_e_goals=player_e_goals,
        champion_futures=champion_futures,
    )


@pytest.fixture(scope="module")
def ev_result(artifacts: PipelineArtifacts) -> PipelineResult:
    """A PipelineResult carrying the EV artifacts (entry/outputs are placeholders; only artifacts used)."""
    from scorito_strategy import StrategyService

    outputs: StrategyOutputs = StrategyService().build_entry(
        Phase.GROUP,
        artifacts.scorelines,
        artifacts.topscorers,
        artifacts.champion,
        artifacts.rules,
        fixtures=artifacts.fixtures,
        objective="ev_points",
        standings_ev=artifacts.total_standings_ev,
        grids=artifacts.grids,
    )
    return PipelineResult(
        entry=outputs.entry,
        outputs=outputs,
        grids=artifacts.grids,
        odds_coverage=len(artifacts.grids),
        artifacts=artifacts,
    )


# --------------------------------------------------------------------------- tests


@pytest.mark.slow
def test_build_contrarian_expected_rank_end_to_end(
    ev_result: PipelineResult, simulator: MonteCarloTournament
) -> None:
    """objective=expected_rank -> a valid contrarian Entry (72 scorelines) + a populated FieldSimReport."""
    res = build_contrarian_entry(
        objective="expected_rank",
        ev_result=ev_result,
        simulator=simulator,
        field_sims=FIELD_SIMS,
        field_seed=SEED,
        n_opponents=40,
    )
    assert isinstance(res, ContrarianResult)
    assert res.objective == "expected_rank"
    assert res.functional == "e_prize"
    # the assembled Entry is a full, valid group entry that round-trips into a fill-sheet.
    assert res.entry.objective == "expected_rank"
    assert len(res.entry.scorelines) == 72
    assert res.entry.champion is not None
    assert res.outputs.fill_sheet  # rendered against the original (iso3) fixtures
    assert res.outputs.sanity_panel
    # the field sim carries directional metrics + their MC SE + the R6 disclaimer.
    assert res.field_sim.n_universes == FIELD_SIMS
    assert res.field_sim.n_opponents == 40
    assert res.field_sim.expected_rank >= 1.0
    assert "expected_prize" in res.field_sim.mc_se
    assert res.field_sim.disclaimer


@pytest.mark.slow
def test_field_sim_p_win_flows_to_entry_p_win_estimate(
    ev_result: PipelineResult, simulator: MonteCarloTournament
) -> None:
    """objective=p_win: the FieldSimReport.p_win is stamped on Entry.p_win_estimate (the existing hook)."""
    res = build_contrarian_entry(
        objective="p_win",
        ev_result=ev_result,
        simulator=simulator,
        field_sims=FIELD_SIMS,
        field_seed=SEED,
        n_opponents=40,
        pool_profile="subleague",
    )
    assert res.functional == "p_win"
    assert 0.0 <= res.field_sim.p_win <= 1.0
    assert res.entry.p_win_estimate == pytest.approx(res.field_sim.p_win)
    assert "p_win" in res.field_sim.mc_se
    # p_win runs with NO prize table, so expected_prize is not measured (CLI prints "n/a", NIT 3).
    assert "expected_prize" not in res.field_sim.mc_se


def test_warm_start_candidate_matches_ev_picks(ev_result: PipelineResult) -> None:
    """The EV warm start handed to the optimizer is the EV-max entry, verbatim (the fixed-point anchor).

    The EV-recovery fixed point (``functional="ev"`` returns the additive optimum unchanged) is proven
    inside jointopt; at the orchestration layer the contrarian path's job is to feed the LITERAL EV picks
    as the warm start, which this asserts (the projection is loss-free).
    """
    from scorito_orchestration.contrarian import ev_entry_to_candidate

    art = ev_result.artifacts
    assert art is not None
    cand = ev_entry_to_candidate(art)
    ev_scorelines = {s.match_id: (s.home_goals, s.away_goals) for s in art.scorelines}
    assert cand.scorelines == ev_scorelines
    assert cand.champion == art.champion
    assert cand.topscorers == tuple(art.topscorers)


def test_leverage_clamp_bounds_the_flip_count(
    ev_result: PipelineResult, simulator: MonteCarloTournament
) -> None:
    """A small positive leverage clamps the contrarian tilt: distinct flips off EV stay within the cap.

    With 72 scorelines + champion + topscorer slate = 74 decision variables, leverage=0.05 caps flips at
    round(0.05 * 74) = 4. The optimizer must never push more variables off the EV warm start than that.
    """
    res = build_contrarian_entry(
        objective="expected_rank",
        ev_result=ev_result,
        simulator=simulator,
        field_sims=FIELD_SIMS,
        field_seed=SEED,
        n_opponents=40,
        leverage=0.05,
    )
    note = next(n for n in res.field_sim.leverage_notes if "flipped off the EV warm start" in n)
    flips = int(note.split(":")[-1])
    n_vars = 72 + 1 + 1
    assert flips <= round(0.05 * n_vars)


def test_ev_points_objective_is_rejected(
    ev_result: PipelineResult, simulator: MonteCarloTournament
) -> None:
    """ev_points is the (unchanged) EV pipeline's objective; the contrarian builder refuses it."""
    with pytest.raises(ContrarianError, match="not a contrarian objective"):
        build_contrarian_entry(
            objective="ev_points", ev_result=ev_result, simulator=simulator, field_sims=FIELD_SIMS
        )


def test_team_naming_mismatch_raises_loudly(
    ev_result: PipelineResult, simulator: MonteCarloTournament
) -> None:
    """A champion_futures key absent from the RichUniverse naming domain must FAIL (no fuzzy match)."""
    art = ev_result.artifacts
    assert art is not None
    # Corrupt the champion_futures with a team token the sim never produces (wrong naming layer).
    bad_futures = dict(art.champion_futures)
    bad_futures["ARGENTINA_iso3_not_martj42"] = 0.05
    bad_art = PipelineArtifacts(
        rules=art.rules,
        fixtures=art.fixtures,
        grids=art.grids,
        scorelines=art.scorelines,
        topscorers=art.topscorers,
        champion=art.champion,
        strengths=art.strengths,
        players=art.players,
        total_standings_ev=art.total_standings_ev,
        player_e_goals=art.player_e_goals,
        champion_futures=bad_futures,
    )
    bad_result = PipelineResult(
        entry=ev_result.entry, outputs=ev_result.outputs, grids=art.grids, artifacts=bad_art
    )
    with pytest.raises(ContrarianError, match="TEAM-NAMING MISMATCH"):
        build_contrarian_entry(
            objective="expected_rank", ev_result=bad_result, simulator=simulator,
            field_sims=FIELD_SIMS, n_opponents=20,
        )


def test_build_champion_candidates_includes_ev_champ_and_top_futures(
    ev_result: PipelineResult,
) -> None:
    """The champion swap set is non-empty, includes the EV warm-start champion + top-futures teams."""
    from scorito_orchestration.contrarian import build_champion_candidates

    art = ev_result.artifacts
    assert art is not None
    cands = build_champion_candidates(art, k=8)
    assert len(cands) >= 2  # not pinned to a single champion
    martj = {c.team.martj42_name for c in cands}
    assert art.champion.team.martj42_name in martj  # type: ignore[union-attr]  # EV champ included
    # the market favourites (A1, B1 in this synthetic graded scenario) are in the swap set.
    assert "A1" in martj
    assert "B1" in martj
    # each candidate's expected_points = p_champion * champion_bonus (rules-derived, not hardcoded).
    bonus = art.rules.champion_bonus.value
    for c in cands:
        assert c.expected_points == pytest.approx(c.p_champion * bonus)


def _ev_result_with_champion(art: PipelineArtifacts, champion: ChampionPick) -> PipelineResult:
    """A PipelineResult whose EV warm-start champion is overridden (the rest of the artifacts reused)."""
    from scorito_strategy import StrategyService

    new_art = PipelineArtifacts(
        rules=art.rules,
        fixtures=art.fixtures,
        grids=art.grids,
        scorelines=art.scorelines,
        topscorers=art.topscorers,
        champion=champion,
        strengths=art.strengths,
        players=art.players,
        total_standings_ev=art.total_standings_ev,
        player_e_goals=art.player_e_goals,
        champion_futures=art.champion_futures,
    )
    outputs = StrategyService().build_entry(
        Phase.GROUP, new_art.scorelines, new_art.topscorers, new_art.champion, new_art.rules,
        fixtures=new_art.fixtures, objective="ev_points", standings_ev=new_art.total_standings_ev,
        grids=new_art.grids,
    )
    return PipelineResult(
        entry=outputs.entry, outputs=outputs, grids=new_art.grids,
        odds_coverage=len(new_art.grids), artifacts=new_art,
    )


@pytest.mark.slow
def test_champion_is_a_live_decision_variable(
    ev_result: PipelineResult, simulator: MonteCarloTournament
) -> None:
    """The champion is now a LIVE swap variable (the inert-lever bug is fixed).

    We pin the EV warm-start champion to a WEAK team (L4 — near-zero P(champion)). With the champion swap
    set wired (top-futures teams), maximizing p_win must move our champion OFF the dead pick onto a team
    that actually wins universes (A1/B1 dominate the synthetic format). A field over-owning A1 (high
    kappa_champion) further rewards taking a less-owned strong champion. The deviation is what proves the
    champion is no longer pinned to the warm start. Also asserts ownership_estimate tracks the FINAL champ.
    """
    from scorito_jointopt import FocalInflationConfig

    art = ev_result.artifacts
    assert art is not None
    # A deliberately dead warm-start champion (a weak team that almost never wins).
    weak_champ = ChampionPick(
        team=_ref("L4"), p_champion=0.0, expected_points=0.0, ownership_estimate=None
    )
    weak_result = _ev_result_with_champion(art, weak_champ)

    crowd = FocalInflationConfig(
        kappa_champion=6.0, kappa_draw=0.0, kappa_decisive=0.0, kappa_topscorer=0.0
    )
    res = build_contrarian_entry(
        objective="p_win",
        ev_result=weak_result,
        simulator=simulator,
        field_sims=600,
        field_seed=SEED,
        n_opponents=80,
        pool_profile="subleague",  # aggressive clamp
        leverage=0.5,
        focal_config=crowd,
    )
    assert res.entry.champion is not None
    # The champion moved OFF the dead warm-start pick (the contrarian lever fired — champion is live).
    assert res.entry.champion.team.martj42_name != "L4"
    # the leverage notes record at least one distinct flip off the EV warm start (champion included).
    note = next(n for n in res.field_sim.leverage_notes if "flipped off the EV warm start" in n)
    assert int(note.split(":")[-1]) >= 1
    # the entry's champion ownership_estimate tracks the ACTUALLY-optimized champion (CLI field_own).
    own = res.entry.champion.ownership_estimate
    assert own is not None and 0.0 <= own <= 1.0
