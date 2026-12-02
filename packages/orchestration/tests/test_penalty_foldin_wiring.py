"""The pipeline's topscorer fold-in WIRING, exercised offline (no network).

The live ``_build_group_entry_async`` does network ingest, so we replicate the EXACT wiring the
pipeline uses for the topscorer step — ``attack_e_goals_by_iso3(grids)`` -> ``team_pen_rates`` ->
``PenaltyFoldinProvider`` wrapping the market provider — over small fixture grids + a fixture inner
provider, and assert:

  * the wired fold-in is APPLIED to a no-market (fallback) curated penalty taker (it enters the slate);
  * the per-team rate down-weights a weak-team taker vs a strong-team taker at equal p_taker/conversion
    (the TUN Ali Abdi fix vs the flat-rate result);
  * disabling ``enable_penalty_foldin`` reverts to pure market E[goals] (no add at all).
"""

from __future__ import annotations

from scorito_contracts import (
    Confidence,
    Phase,
    Player,
    Position,
    ScoringRules,
    TeamRef,
    get_settings,
)
from scorito_orchestration.strengths import attack_e_goals_by_iso3
from scorito_topscorers import (
    PenaltyFoldinProvider,
    TopscorerService,
    TopscorersSettings,
    parse_penalty_takers,
    team_pen_rates,
)
from scorito_topscorers.penalty_foldin import NATIONAL_CURATED_SOURCE
from scorito_topscorers.types import GoalEstimate


def _player(pid: str, name: str, t: TeamRef, pos: Position, *, pen: bool = False) -> Player:
    return Player(
        player_id=pid,
        display=name,
        team=t,
        position=pos,
        position_source="verified",
        is_penalty_taker=pen,
    )


def _pen_row(pid: str, iso: str) -> dict[str, str]:
    return {
        "player_id": pid, "team_iso3": iso, "role": "penalty_primary",
        "p_taker": "0.75", "conversion": "0.75", "source": NATIONAL_CURATED_SOURCE,
    }


class _FallbackOnly:
    """Stand-in for MarketEGoalsProvider with NO market coverage: every player is a fallback."""

    def __init__(self, by_id: dict[str, float]) -> None:
        self._by_id = by_id

    def estimate(self, player: Player, phase: Phase) -> GoalEstimate:
        return GoalEstimate(
            expected_goals=self._by_id.get(player.player_id, 0.0),
            backend="fbref_xg",
            confidence=Confidence.PROVISIONAL,
        )


def _rules() -> ScoringRules:
    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


def _team_pens_from_grids(b) -> dict[str, float]:  # noqa: ANN001
    """The pipeline's per-team pen-rate map: attack_e_goals_by_iso3(grids) -> team_pen_rates."""
    esp = b.team("ESP", "Spain")
    tun = b.team("TUN", "Tunisia")
    fx = b.FixtureDraw(
        matches=(
            b.match("m1", "A", esp, tun),
            b.match("m2", "A", tun, esp),
        ),
        groups={"A": (esp, tun)},
    )
    grids = [
        b.lam_grid("m1", 2.6, 0.5),  # ESP big attack, TUN small
        b.lam_grid("m2", 0.5, 2.5),  # TUN small attack, ESP big
    ]
    s = TopscorersSettings()
    return team_pen_rates(
        attack_e_goals_by_iso3(fx, grids),
        base=s.team_expected_pens_per_match,
        floor=s.pen_rate_scale_floor,
        cap=s.pen_rate_scale_cap,
    )


def test_per_team_rate_map_from_grids_scales(b) -> None:  # noqa: ANN001
    pens = _team_pens_from_grids(b)
    assert pens["ESP"] > 0.25 > pens["TUN"]  # strong up-weighted, weak down-weighted vs the flat base


def test_wired_foldin_applied_and_downweights_weak_team(b) -> None:  # noqa: ANN001
    """The wired provider folds a no-market curated taker in, with the weak team down-weighted."""
    esp = b.team("ESP", "Spain")
    tun = b.team("TUN", "Tunisia")
    esp_taker = _player("ESP_x", "Strong Pen Def", esp, Position.DEF, pen=True)
    tun_taker = _player("TUN_y", "Weak Pen Def", tun, Position.DEF, pen=True)
    table = parse_penalty_takers([_pen_row("ESP_x", "ESP"), _pen_row("TUN_y", "TUN")])
    pens = _team_pens_from_grids(b)
    s = TopscorersSettings()
    inner = _FallbackOnly({"ESP_x": 0.05, "TUN_y": 0.05})

    folded = PenaltyFoldinProvider(
        inner, table, n_phase_matches=3, settings=s, team_pens_by_iso3=pens
    )
    esp_est = folded.estimate(esp_taker, Phase.GROUP)
    tun_est = folded.estimate(tun_taker, Phase.GROUP)
    # both folded above their 0.05 base; strong strictly above weak (the TUN Ali Abdi fix)
    assert esp_est.expected_goals > 0.05
    assert tun_est.expected_goals > 0.05
    assert esp_est.expected_goals > tun_est.expected_goals
    # the weak-team add is below the FLAT 0.25-rate add (down-weighted vs the old behaviour)
    flat_add = 0.25 * 0.75 * 0.75 * 3
    assert (tun_est.expected_goals - 0.05) < flat_add


def test_disabling_foldin_reverts_to_pure_market_e_goals(b) -> None:  # noqa: ANN001
    """With enable_penalty_foldin=False the pipeline keeps the bare market provider (no add)."""
    esp = b.team("ESP", "Spain")
    taker = _player("ESP_x", "Strong Pen Def", esp, Position.DEF, pen=True)
    table = parse_penalty_takers([_pen_row("ESP_x", "ESP")])
    pens = _team_pens_from_grids(b)
    inner = _FallbackOnly({"ESP_x": 0.05})

    # The pipeline only WRAPS when enable_penalty_foldin; mirror that branch here.
    s_off = TopscorersSettings(enable_penalty_foldin=False)
    if s_off.enable_penalty_foldin:  # pragma: no cover - it is False
        provider = PenaltyFoldinProvider(
            inner, table, n_phase_matches=3, settings=s_off, team_pens_by_iso3=pens
        )
    else:
        provider = inner  # type: ignore[assignment]
    est = provider.estimate(taker, Phase.GROUP)
    assert est.expected_goals == 0.05  # pure market/fallback E[goals]; nothing folded in

    # Defence-in-depth: even if wrapped, folded_estimate respects the disabled flag (returns base).
    wrapped_off = PenaltyFoldinProvider(
        inner, table, n_phase_matches=3, settings=s_off, team_pens_by_iso3=pens
    )
    assert wrapped_off.estimate(taker, Phase.GROUP).expected_goals == 0.05


def test_wired_foldin_lifts_no_market_pen_def_onto_slate(b) -> None:  # noqa: ANN001
    """End-to-end via TopscorerService: a no-market curated DEF clears the DEF floor only WITH the fold-in."""
    esp = b.team("ESP", "Spain")
    pen_def = _player("ESP_x", "Strong Pen Def", esp, Position.DEF, pen=True)
    table = parse_penalty_takers([_pen_row("ESP_x", "ESP")])
    pens = _team_pens_from_grids(b)
    rules = _rules()
    s = TopscorersSettings(strict_provisional=False)
    inner = _FallbackOnly({"ESP_x": 0.05})  # 0.05 < DEF floor 0.45

    # without the fold-in: below the floor -> NoCandidatesError (no selectable candidate)
    svc = TopscorerService(settings=s)
    rows = svc.rank_candidates(Phase.GROUP, [pen_def], rules, e_goals_provider=inner)
    assert not rows[0].selectable

    folded = PenaltyFoldinProvider(
        inner, table, n_phase_matches=3, settings=s, team_pens_by_iso3=pens
    )
    picks = svc.pick_topscorers(Phase.GROUP, [pen_def], rules, e_goals_provider=folded)
    assert [p.player.player_id for p in picks] == ["ESP_x"]  # now on the slate
