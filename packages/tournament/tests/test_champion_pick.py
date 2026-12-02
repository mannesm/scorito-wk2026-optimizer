"""champion_pick helpers (forecast + market fallback) produce valid ChampionPick objects."""

from __future__ import annotations

import pytest
from scorito_contracts import ChampionPick, ScoringRules, TeamRef
from scorito_tournament import (
    MonteCarloTournament,
    SimulationError,
    TeamStrength,
    TournamentFormat,
    best_champion_pick_from_forecast,
    champion_pick_from_forecast,
    champion_pick_from_market,
)


def _rules(bonus: float = 75.0) -> ScoringRules:
    """A minimal ScoringRules carrying only champion_bonus (the value we depend on here)."""
    return ScoringRules.from_yaml(_repo_rules_path())


def _repo_rules_path():
    from scorito_contracts import get_settings

    return get_settings().scoring_rules_path


def _ref(key: str) -> TeamRef:
    return TeamRef(iso3=key, display=key, martj42_name=key)


def test_champion_pick_from_forecast(
    synthetic_format: TournamentFormat,
    graded_strengths: dict[str, TeamStrength],
    tiebreakers: tuple[str, ...],
) -> None:
    sim = MonteCarloTournament(synthetic_format, tiebreakers, rho=-0.13)
    f = sim.forecast(graded_strengths, n_sims=2000, seed=7)
    rules = _rules()
    ref = _ref("A1")
    pick = champion_pick_from_forecast(f, rules, ref, team_key="A1")
    assert isinstance(pick, ChampionPick)
    assert pick.team == ref
    assert pick.p_champion == f.p_champion["A1"].p
    assert pick.expected_points == pytest.approx(pick.p_champion * rules.champion_bonus.value)
    assert pick.ownership_estimate is None


def test_best_champion_pick_from_forecast_picks_top(
    synthetic_format: TournamentFormat,
    graded_strengths: dict[str, TeamStrength],
    tiebreakers: tuple[str, ...],
) -> None:
    sim = MonteCarloTournament(synthetic_format, tiebreakers, rho=-0.13)
    f = sim.forecast(graded_strengths, n_sims=2000, seed=7)
    rules = _rules()
    refs = {t: _ref(t) for t in synthetic_format.all_teams()}
    pick = best_champion_pick_from_forecast(f, rules, refs)
    assert pick.team.iso3 == "A1"  # dominant team
    assert pick.expected_points == pytest.approx(pick.p_champion * rules.champion_bonus.value)


def test_champion_pick_from_market_fallback() -> None:
    rules = _rules()
    futures = {"BRA": 0.22, "FRA": 0.18, "ARG": 0.16, "ENG": 0.12}
    refs = {k: _ref(k) for k in futures}
    pick = champion_pick_from_market(futures, rules, refs)
    assert pick.team.iso3 == "BRA"
    # renormalized: 0.22 / sum
    assert pick.p_champion == pytest.approx(0.22 / sum(futures.values()))
    assert pick.expected_points == pytest.approx(pick.p_champion * rules.champion_bonus.value)


def test_champion_pick_from_market_empty_raises() -> None:
    rules = _rules()
    with pytest.raises(SimulationError):
        champion_pick_from_market({}, rules, {})


def test_champion_pick_unknown_key_raises(
    synthetic_format: TournamentFormat,
    graded_strengths: dict[str, TeamStrength],
    tiebreakers: tuple[str, ...],
) -> None:
    sim = MonteCarloTournament(synthetic_format, tiebreakers, rho=-0.13)
    f = sim.forecast(graded_strengths, n_sims=500, seed=7)
    rules = _rules()
    with pytest.raises(SimulationError):
        champion_pick_from_forecast(f, rules, _ref("NOPE"), team_key="NOPE")
