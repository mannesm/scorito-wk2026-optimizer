"""Strategy hand-off (WP9 AC7): FieldSimReport -> StrategyService.build_entry(field_sim=...) -> p_win.

The contrarian re-rank produces a FieldSimReport; the EXISTING StrategyService routes it to
ObjectiveContext.field_sim and PWinObjective reads getattr(field_sim, "p_win"). ZERO strategy change. We
prove the duck-typed hand-off populates Entry.p_win_estimate end-to-end with the REAL StrategyService.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from scorito_contracts import (
    ChampionPick,
    FixtureDraw,
    GridSource,
    Match,
    Phase,
    Player,
    Position,
    ScorelinePick,
    ScoringRules,
    TeamRef,
    TopscorerPick,
    get_settings,
)
from scorito_jointopt import R6_DISCLAIMER, FieldSimReport
from scorito_strategy.service import StrategyService


def _ref(iso: str) -> TeamRef:
    return TeamRef(iso3=iso, display=f"Team {iso}", martj42_name=iso)


def _build_72_draw() -> FixtureDraw:
    matches: list[Match] = []
    groups: dict[str, tuple[TeamRef, ...]] = {}
    base = datetime(2026, 6, 12, 12, 0, tzinfo=UTC)
    letters = [chr(ord("A") + i) for i in range(12)]
    for gi, g in enumerate(letters):
        teams = [_ref(f"{g}{k}") for k in range(4)]
        groups[g] = tuple(teams)
        mi = 0
        for i in range(4):
            for j in range(i + 1, 4):
                matches.append(
                    Match(
                        match_id=f"G{g}M{mi}",
                        phase=Phase.GROUP,
                        group=g,
                        home=teams[i],
                        away=teams[j],
                        kickoff_utc=base.replace(hour=12 + (gi + mi) % 12),
                        neutral=True,
                    )
                )
                mi += 1
    return FixtureDraw(matches=tuple(matches), groups=groups)


def _scorelines(draw: FixtureDraw) -> list[ScorelinePick]:
    return [
        ScorelinePick(
            match_id=m.match_id,
            home_goals=1,
            away_goals=0,
            expected_points=20.0,
            grid_source=GridSource.MARKET,
        )
        for m in draw.matches
    ]


def _topscorers(rules: ScoringRules) -> list[TopscorerPick]:
    count = rules.topscorer_count(Phase.GROUP)
    out: list[TopscorerPick] = []
    for i in range(count):
        out.append(
            TopscorerPick(
                phase=Phase.GROUP,
                player=Player(
                    player_id=f"P{i}",
                    display=f"P{i}",
                    team=_ref(f"A{i % 4}"),
                    position=Position.ATT,
                ),
                expected_goals=1.0,
                expected_points=8.0,
            )
        )
    return out


@pytest.fixture(scope="module")
def verified_rules() -> ScoringRules:
    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


def test_field_sim_report_populates_p_win_estimate(verified_rules: ScoringRules) -> None:
    """A FieldSimReport handed to the REAL StrategyService stamps Entry.p_win_estimate via the objective."""
    draw = _build_72_draw()
    report = FieldSimReport(
        p_win=0.0123,
        expected_rank=4567.0,
        expected_prize=12.5,
        mc_se={"p_win": 0.002},
        leverage_notes=("flipped champion off the favourite",),
        disclaimer=R6_DISCLAIMER,
        objective="p_win",
        n_universes=600,
        n_opponents=200,
    )
    champion = ChampionPick(team=_ref("A0"), p_champion=0.2, expected_points=50.0, ownership_estimate=0.31)

    svc = StrategyService()
    outputs = svc.build_entry(
        Phase.GROUP,
        _scorelines(draw),
        _topscorers(verified_rules),
        champion,
        verified_rules,
        fixtures=draw,
        objective="p_win",
        field_sim=report,
    )
    # The existing PWinObjective read getattr(field_sim, "p_win") and stamped it on the Entry.
    assert outputs.entry.p_win_estimate == pytest.approx(0.0123)
    # The objective score IS the p_win (the PWinObjective returns the field-sim p_win).
    assert outputs.objective_score == pytest.approx(0.0123)
    # The champion ownership_estimate carried through the assembly unchanged.
    assert outputs.entry.champion is not None
    assert outputs.entry.champion.ownership_estimate == pytest.approx(0.31)


def test_field_sim_report_is_duck_typed_p_win_carrier() -> None:
    """FieldSimReport exposes .p_win as a plain attribute (the only contract the strategy hook requires)."""
    report = FieldSimReport(p_win=0.5, expected_rank=1.0, expected_prize=2.0)
    assert getattr(report, "p_win") == pytest.approx(0.5)  # noqa: B009 - mirrors the strategy hook's access
    assert report.disclaimer == R6_DISCLAIMER  # default R6 disclaimer always present
    assert isinstance(report.mc_se, dict)


def test_expected_rank_objective_also_reads_report(verified_rules: ScoringRules) -> None:
    """The expected_rank objective also reads p_win off the report (same hook, no strategy change)."""
    draw = _build_72_draw()
    report = FieldSimReport(p_win=0.044, expected_rank=10.0, expected_prize=1.0)
    champion = ChampionPick(team=_ref("A0"), p_champion=0.2, expected_points=50.0)
    svc = StrategyService()
    outputs = svc.build_entry(
        Phase.GROUP,
        _scorelines(draw),
        _topscorers(verified_rules),
        champion,
        verified_rules,
        fixtures=draw,
        objective="expected_rank",
        field_sim=report,
    )
    assert outputs.entry.p_win_estimate == pytest.approx(0.044)
