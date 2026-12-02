"""Offline tests for the curated penalty / set-piece E[goals] fold-in (the no-market pick-driver).

Asserts: the fold-in ADDS in the FALLBACK branch and is SUPPRESSED when a market price exists (the
double-count guard, ADR-0011); a penalty contribution STRICTLY outranks an equal-base set-piece
contribution; and the gate (flag + national_curated penalty_takers row) is honoured. No network.
"""

from __future__ import annotations

import pytest
from scorito_contracts import Confidence, Phase, Player, Position, ScoringRules, get_settings
from scorito_topscorers import (
    PenaltyFoldinProvider,
    TopscorersSettings,
    folded_estimate,
    parse_penalty_takers,
    penalty_e_goals,
    rank_candidates,
    team_pen_rate_from_attack,
    team_pen_rates,
)
from scorito_topscorers.penalty_foldin import NATIONAL_CURATED_SOURCE
from scorito_topscorers.types import GoalEstimate

from .conftest import player, team


def _real_rules() -> ScoringRules:
    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


def _table(rows):  # noqa: ANN001
    return parse_penalty_takers(rows)


def _pen_row(pid, iso="BRA", role="penalty_primary", p_taker="0.75", conv="0.8"):  # noqa: ANN001
    return {
        "player_id": pid, "team_iso3": iso, "role": role,
        "p_taker": p_taker, "conversion": conv, "source": NATIONAL_CURATED_SOURCE,
    }


def _sp_row(pid, iso="BRA", conv="0.75"):  # noqa: ANN001
    return {
        "player_id": pid, "team_iso3": iso, "role": "set_piece",
        "p_taker": "", "conversion": conv, "source": NATIONAL_CURATED_SOURCE,
    }


def _fallback(e: float) -> GoalEstimate:
    return GoalEstimate(expected_goals=e, backend="fbref_xg", confidence=Confidence.PROVISIONAL)


def _market(e: float) -> GoalEstimate:
    return GoalEstimate(expected_goals=e, backend="market", confidence=Confidence.VERIFIED)


# --------------------------------------------------------------------------- pure pen_e_goals


def test_penalty_e_goals_formula() -> None:
    table = _table([_pen_row("x", p_taker="0.75", conv="0.8")])
    rec = table.penalty_record("x")
    assert rec is not None
    s = TopscorersSettings()  # team_expected_pens_per_match default 0.25
    got = penalty_e_goals(rec, n_phase_matches=3, settings=s)
    assert got == pytest.approx(0.25 * 0.75 * 0.8 * 3)


# --------------------------------------------------------------------------- fold-in add vs suppress


def test_foldin_adds_in_fallback_branch() -> None:
    bra = team("BRA", "Brazil")
    pen_def = player("d", "Pen Def", bra, Position.DEF, pen=True)
    table = _table([_pen_row("d", p_taker="0.75", conv="0.8")])
    s = TopscorersSettings()
    out = folded_estimate(pen_def, _fallback(0.05), table, n_phase_matches=3, settings=s)
    assert out.expected_goals == pytest.approx(0.05 + 0.25 * 0.75 * 0.8 * 3)
    assert out.backend == "fbref_xg"  # still a fallback estimate


def test_foldin_suppressed_when_market_price_present() -> None:
    """DOUBLE-COUNT SUPPRESSION: a market-backed estimate is returned UNCHANGED (ADR-0011)."""
    bra = team("BRA", "Brazil")
    pen_def = player("d", "Pen Def", bra, Position.DEF, pen=True)
    table = _table([_pen_row("d")])
    s = TopscorersSettings()
    market = _market(0.5)
    out = folded_estimate(pen_def, market, table, n_phase_matches=3, settings=s)
    assert out is market  # unchanged object; nothing added
    assert out.expected_goals == 0.5


def test_foldin_requires_flag_and_curated_row() -> None:
    bra = team("BRA", "Brazil")
    # player flagged but NO penalty_takers row -> no add
    flagged_norow = player("d", "Pen Def", bra, Position.DEF, pen=True)
    empty = _table([])
    s = TopscorersSettings()
    assert folded_estimate(flagged_norow, _fallback(0.05), empty, n_phase_matches=3,
                           settings=s).expected_goals == 0.05

    # penalty_takers row present but player NOT flagged -> no add
    not_flagged = player("d", "Pen Def", bra, Position.DEF, pen=False)
    table = _table([_pen_row("d")])
    assert folded_estimate(not_flagged, _fallback(0.05), table, n_phase_matches=3,
                           settings=s).expected_goals == 0.05

    # row present but wrong source (not national_curated) -> no add
    foreign = _table([{**_pen_row("d"), "source": "some_other"}])
    assert folded_estimate(flagged_norow, _fallback(0.05), foreign, n_phase_matches=3,
                           settings=s).expected_goals == 0.05


# --------------------------------------------------------------------------- penalty > set-piece


def test_penalty_outranks_equal_base_setpiece() -> None:
    """A penalty contribution must STRICTLY exceed an equal-base set-piece-only contribution.

    Two players with the SAME base fallback E[goals]: one a primary penalty taker, one a set-piece-only
    taker with a TRUSTED set-piece-goals record. The penalty player's folded E[goals] must be strictly
    higher (the set-piece secondary is a fraction of a small backup-level reference term).
    """
    bra = team("BRA", "Brazil")
    pen = player("pen", "Pen Taker", bra, Position.MID, pen=True)
    sp = player("sp", "SP Taker", bra, Position.MID, setp=True)
    table = _table([_pen_row("pen", p_taker="0.75", conv="0.8"), _sp_row("sp", conv="0.8")])
    s = TopscorersSettings()
    spg = {"sp": 5.0}  # clears the secondary floor
    base = 0.1
    pen_out = folded_estimate(pen, _fallback(base), table, n_phase_matches=3, settings=s,
                              setpiece_goals_by_id=spg)
    sp_out = folded_estimate(sp, _fallback(base), table, n_phase_matches=3, settings=s,
                             setpiece_goals_by_id=spg)
    assert pen_out.expected_goals > sp_out.expected_goals
    # set-piece-only add uses the small backup-level reference probability * fraction
    sp_add = sp_out.expected_goals - base
    assert sp_add == pytest.approx(
        s.setpiece_secondary_fraction * s.team_expected_pens_per_match
        * s.setpiece_ref_p_taker * 0.8 * 3
    )


def test_setpiece_secondary_is_fraction_of_own_penalty_when_both() -> None:
    """A player who is BOTH a penalty AND set-piece taker: the set-piece add is a strict fraction of
    THEIR OWN penalty add — so a player's set-piece bonus never reaches their penalty contribution."""
    bra = team("BRA", "Brazil")
    both = player("b", "Both", bra, Position.MID, pen=True, setp=True)
    table = _table([_pen_row("b", p_taker="0.75", conv="0.8"), _sp_row("b", conv="0.8")])
    s = TopscorersSettings()
    base = 0.1
    out = folded_estimate(both, _fallback(base), table, n_phase_matches=3, settings=s,
                          setpiece_goals_by_id={"b": 4.0})
    pen_add = 0.25 * 0.75 * 0.8 * 3
    sp_add = s.setpiece_secondary_fraction * pen_add
    assert out.expected_goals == pytest.approx(base + pen_add + sp_add)
    assert sp_add < pen_add  # strictly less than the player's own penalty contribution


def test_setpiece_secondary_needs_trusted_goals_floor() -> None:
    bra = team("BRA", "Brazil")
    sp = player("sp", "SP Taker", bra, Position.MID, setp=True)
    table = _table([_sp_row("sp")])
    s = TopscorersSettings()
    # below the floor (or absent) -> no set-piece add
    assert folded_estimate(sp, _fallback(0.1), table, n_phase_matches=3, settings=s,
                           setpiece_goals_by_id={"sp": 1.0}).expected_goals == 0.1
    assert folded_estimate(sp, _fallback(0.1), table, n_phase_matches=3, settings=s,
                           setpiece_goals_by_id={}).expected_goals == 0.1


# --------------------------------------------------------------------------- end-to-end via provider


class _ConstFallback:
    """Inner provider returning a FALLBACK estimate by player_id (so the fold-in applies)."""

    def __init__(self, by_id: dict[str, float]) -> None:
        self._by_id = by_id

    def estimate(self, player: Player, phase: Phase) -> GoalEstimate:
        return _fallback(self._by_id.get(player.player_id, 0.0))


def test_provider_lets_no_market_pen_def_clear_floor() -> None:
    """A no-market penalty-taking DEF below the DEF floor WITHOUT the fold-in clears it WITH it."""
    bra = team("BRA", "Brazil")
    pen_def = player("d", "Pen Def", bra, Position.DEF, pen=True)
    rules = _real_rules()
    s = TopscorersSettings(strict_provisional=False)
    inner = _ConstFallback({"d": 0.05})  # 0.05 < DEF floor 0.45
    table = _table([_pen_row("d", p_taker="0.75", conv="0.8")])

    without = rank_candidates(Phase.GROUP, [pen_def], rules, e_goals_provider=inner, settings=s)[0]
    assert not without.selectable  # below the DEF floor

    folded = PenaltyFoldinProvider(inner, table, n_phase_matches=3, settings=s)
    with_row = rank_candidates(Phase.GROUP, [pen_def], rules, e_goals_provider=folded, settings=s)[0]
    assert with_row.expected_goals == pytest.approx(0.05 + 0.25 * 0.75 * 0.8 * 3)
    assert with_row.selectable  # now clears the DEF floor -> can enter the slate


def test_provider_suppresses_market_player() -> None:
    """A market-backed inner estimate is NOT folded in by the provider (suppression end-to-end)."""
    bra = team("BRA", "Brazil")
    pen_att = player("a", "Pen Att", bra, Position.ATT, pen=True)

    class _Market:
        def estimate(self, player: Player, phase: Phase) -> GoalEstimate:
            return _market(0.5)

    table = _table([_pen_row("a")])
    s = TopscorersSettings()
    folded = PenaltyFoldinProvider(_Market(), table, n_phase_matches=3, settings=s)
    est = folded.estimate(pen_att, Phase.GROUP)
    assert est.expected_goals == 0.5
    assert est.backend == "market"


# --------------------------------------------------------------------------- team-specific pen rate


def test_team_pen_rate_from_attack_scales_around_base() -> None:
    """A strong attack > base > a weak attack; an average team == base; clamps at floor/cap."""
    base, floor, cap = 0.25, 0.4, 2.0
    mean = 1.5
    # average team -> exactly base
    assert team_pen_rate_from_attack(1.5, mean, base=base, floor=floor, cap=cap) == pytest.approx(base)
    # strong attack -> above base (1.8x mean still under the 2.0 cap)
    strong = team_pen_rate_from_attack(2.7, mean, base=base, floor=floor, cap=cap)
    # weak attack -> below base (0.6x mean still above the 0.4 floor)
    weak = team_pen_rate_from_attack(0.9, mean, base=base, floor=floor, cap=cap)
    assert strong > base > weak
    assert strong == pytest.approx(base * (2.7 / 1.5))
    assert weak == pytest.approx(base * (0.9 / 1.5))


def test_team_pen_rate_clamped_at_floor_and_cap() -> None:
    base, floor, cap = 0.25, 0.4, 2.0
    mean = 1.5
    # an extreme attack is capped (3.0/1.5 = 2.0x is the cap boundary; 4.5/1.5 = 3.0x clamps to 2.0)
    capped = team_pen_rate_from_attack(4.5, mean, base=base, floor=floor, cap=cap)
    assert capped == pytest.approx(base * cap)
    # a near-zero attack is floored (0.1/1.5 ~= 0.067x clamps up to the 0.4 floor)
    floored = team_pen_rate_from_attack(0.1, mean, base=base, floor=floor, cap=cap)
    assert floored == pytest.approx(base * floor)


def test_team_pen_rate_degenerate_mean_falls_back_to_base() -> None:
    # mean_attack <= 0 -> unscaled base (no divide-by-zero)
    assert team_pen_rate_from_attack(1.0, 0.0, base=0.25, floor=0.4, cap=2.0) == 0.25


def test_team_pen_rates_map() -> None:
    rates = team_pen_rates(
        {"ESP": 2.4, "FRA": 2.1, "TUN": 0.8}, base=0.25, floor=0.4, cap=2.0
    )
    # mean = (2.4 + 2.1 + 0.8) / 3 = 1.766...
    mean = (2.4 + 2.1 + 0.8) / 3
    assert rates["ESP"] == pytest.approx(0.25 * (2.4 / mean))
    assert rates["FRA"] == pytest.approx(0.25 * (2.1 / mean))
    assert rates["TUN"] == pytest.approx(0.25 * (0.8 / mean))
    assert rates["ESP"] > rates["FRA"] > rates["TUN"]
    assert rates["TUN"] < 0.25 < rates["ESP"]  # weak down-weighted, strong up-weighted vs flat base
    assert team_pen_rates({}, base=0.25, floor=0.4, cap=2.0) == {}


def test_penalty_e_goals_uses_per_team_rate_when_supplied() -> None:
    table = _table([_pen_row("x", iso="ESP", p_taker="0.75", conv="0.8")])
    rec = table.penalty_record("x")
    assert rec is not None
    s = TopscorersSettings()  # base 0.25
    # per-team rate of 0.40 for ESP overrides the flat 0.25
    got = penalty_e_goals(rec, n_phase_matches=3, settings=s, team_pens_by_iso3={"ESP": 0.40})
    assert got == pytest.approx(0.40 * 0.75 * 0.8 * 3)
    # absent team -> falls back to the flat base
    got_flat = penalty_e_goals(rec, n_phase_matches=3, settings=s, team_pens_by_iso3={"FRA": 0.40})
    assert got_flat == pytest.approx(0.25 * 0.75 * 0.8 * 3)


def test_strong_team_taker_outweighs_weak_team_taker_at_equal_p_and_conversion() -> None:
    """At EQUAL p_taker/conversion, a strong-attack team's taker gets a bigger fold-in than a weak one.

    This is the TUN Ali Abdi fix: with the flat 0.25 the weak-team taker matched the strong-team one;
    with the per-team rate the weak team is down-weighted and the strong team up-weighted.
    """
    esp = team("ESP", "Spain")
    tun = team("TUN", "Tunisia")
    esp_taker = player("esp_d", "Strong Pen Def", esp, Position.DEF, pen=True)
    tun_taker = player("tun_d", "Weak Pen Def", tun, Position.DEF, pen=True)
    table = _table([
        _pen_row("esp_d", iso="ESP", p_taker="0.75", conv="0.75"),
        _pen_row("tun_d", iso="TUN", p_taker="0.75", conv="0.75"),  # IDENTICAL p_taker/conversion
    ])
    s = TopscorersSettings()
    # strong attack rate > base > weak attack rate (as team_pen_rates would produce)
    team_pens = {"ESP": 0.40, "TUN": 0.12}
    base_e = 0.05
    esp_out = folded_estimate(
        esp_taker, _fallback(base_e), table, n_phase_matches=3, settings=s, team_pens_by_iso3=team_pens
    )
    tun_out = folded_estimate(
        tun_taker, _fallback(base_e), table, n_phase_matches=3, settings=s, team_pens_by_iso3=team_pens
    )
    assert esp_out.expected_goals > tun_out.expected_goals
    # and the weak-team add is strictly below the FLAT-rate add (the down-weight is real)
    flat_add = 0.25 * 0.75 * 0.75 * 3
    tun_add = tun_out.expected_goals - base_e
    assert tun_add < flat_add


def test_provider_threads_per_team_rate() -> None:
    """The PenaltyFoldinProvider applies the per-team rate map to its folded estimates."""
    esp = team("ESP", "Spain")
    taker = player("esp_d", "Strong Pen Def", esp, Position.DEF, pen=True)
    table = _table([_pen_row("esp_d", iso="ESP", p_taker="0.75", conv="0.8")])
    s = TopscorersSettings()
    inner = _ConstFallback({"esp_d": 0.05})
    folded = PenaltyFoldinProvider(
        inner, table, n_phase_matches=3, settings=s, team_pens_by_iso3={"ESP": 0.40}
    )
    est = folded.estimate(taker, Phase.GROUP)
    assert est.expected_goals == pytest.approx(0.05 + 0.40 * 0.75 * 0.8 * 3)
