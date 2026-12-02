"""E[goals] math: de-vig, the -ln(1-p) conversion, name join, phase aggregation, fallback."""

from __future__ import annotations

import math

import pytest
from scorito_contracts import OddsQuote, Position
from scorito_topscorers.config import TopscorersSettings
from scorito_topscorers.errors import GoalEstimateError
from scorito_topscorers.expected_goals import (
    SCORER_ANYTIME,
    devig_anytime_scorer,
    expected_matches_in_phase,
    expected_phase_goals,
    match_player_to_outcome,
    p_score_to_expected_goals,
    per_match_goal_rate,
)
from scorito_topscorers.types import TeamXGContext

from .conftest import player, scorer_snapshot, team


def _realistic_book() -> OddsQuote:
    """A ~20-player anytime-scorer YES book whose implied YES legs sum to ~3 (the team's xG).

    Anytime-scorer is INDEPENDENT YES/NO per player, so we must NOT normalize these to 1.
    """
    odds = {
        "Star Striker": 2.0,  # implied 0.50 (a prolific scorer)
        "Second Striker": 2.5,
        "Winger A": 3.0,
        "Winger B": 3.2,
        "Attacking Mid": 3.5,
        "Box Mid": 5.0,
        "Holding Mid": 9.0,
        "Wingback L": 9.0,
        "Wingback R": 10.0,
        "Penalty Defender": 11.0,
        "Centre Back A": 17.0,
        "Centre Back B": 21.0,
        "Sub Striker": 4.0,
        "Sub Winger": 6.0,
        "Sub Mid": 12.0,
        "Sub Def": 26.0,
        "Fullback Sub": 23.0,
        "Veteran Mid": 15.0,
        "Young Forward": 8.0,
        "Keeper": 251.0,
    }
    return OddsQuote(market=SCORER_ANYTIME, bookmaker="pinnacle", outcomes=odds)


def test_devig_is_independent_not_normalized() -> None:
    """A realistic ~20-player book: YES legs sum to ~3 and a 1/2.0 player stays ~0.45-0.50.

    The old (wrong) mutually-exclusive normalization would crush 0.50 -> ~0.15. We de-vig each leg
    independently (per-leg margin only), so magnitudes are preserved.
    """
    quote = _realistic_book()
    settings = TopscorersSettings(anytime_leg_overround=0.06)
    p = devig_anytime_scorer(quote, settings=settings)
    # NOT normalized: the YES legs still sum to ~the team's expected goals (~3), well above 1
    assert sum(p.values()) > 2.0
    # the 1/2.0 ~= 0.50 player stays in [0.45, 0.50], not crushed to ~0.15
    assert 0.45 <= p["Star Striker"] <= 0.50
    # per-leg margin removal: raw implied 0.50 -> 0.50/1.06 ~= 0.4717
    assert math.isclose(p["Star Striker"], 0.50 / 1.06, rel_tol=1e-9)
    # ordering preserved
    assert p["Star Striker"] > p["Penalty Defender"] > p["Keeper"]


def test_devig_clamps_and_does_not_crash_on_sparse_book() -> None:
    """A 1-player / short book with a very short YES price must NOT push p>=1 (crash on -ln(1-p))."""
    settings = TopscorersSettings(anytime_leg_overround=0.06, anytime_p_clamp_max=0.95)
    # a near-certain scorer at 1.02 -> raw implied 0.98, /1.06 -> 0.925 (under clamp)
    quote = OddsQuote(market=SCORER_ANYTIME, bookmaker="b", outcomes={"Nailed On": 1.02})
    p = devig_anytime_scorer(quote, settings=settings)
    assert 0.0 <= p["Nailed On"] <= 0.95
    # downstream conversion is finite (would have crashed under the old normalize-then-clamp path)
    assert math.isfinite(p_score_to_expected_goals(p["Nailed On"]))
    # with zero leg margin a near-certain price would push p -> ~1.0 and crash -ln(1-p); the clamp
    # caps it at anytime_p_clamp_max so the conversion stays finite.
    settings0 = TopscorersSettings(anytime_leg_overround=0.0, anytime_p_clamp_max=0.95)
    quote2 = OddsQuote(market=SCORER_ANYTIME, bookmaker="b", outcomes={"Certain": 1.001})
    p2 = devig_anytime_scorer(quote2, settings=settings0)
    assert p2["Certain"] == 0.95  # clamped (raw 0.999 -> capped at 0.95)
    assert math.isfinite(p_score_to_expected_goals(p2["Certain"]))


def test_devig_rejects_bad_odds() -> None:
    with pytest.raises(GoalEstimateError):
        devig_anytime_scorer(
            OddsQuote(market=SCORER_ANYTIME, bookmaker="b", outcomes={"A": 1.0})
        )
    with pytest.raises(GoalEstimateError):
        devig_anytime_scorer(
            OddsQuote(market=SCORER_ANYTIME, bookmaker="b", outcomes={})
        )


def test_p_score_to_expected_goals_is_neg_log() -> None:
    # AC#6: lambda = -ln(1 - p), NOT p. (the correctness trap)
    for p in (0.1, 0.3, 0.5, 0.65):
        assert math.isclose(p_score_to_expected_goals(p), -math.log(1.0 - p), rel_tol=1e-12)
    # E[goals] > p for any p>0 — using p directly would understate prolific scorers
    assert p_score_to_expected_goals(0.5) > 0.5
    assert math.isclose(p_score_to_expected_goals(0.0), 0.0, abs_tol=1e-12)


def test_p_score_to_expected_goals_is_monotone() -> None:
    vals = [p_score_to_expected_goals(p) for p in (0.05, 0.2, 0.4, 0.6, 0.8)]
    assert vals == sorted(vals)
    assert all(b > a for a, b in zip(vals, vals[1:], strict=False))


def test_p_score_out_of_range_raises() -> None:
    with pytest.raises(GoalEstimateError):
        p_score_to_expected_goals(1.0)
    with pytest.raises(GoalEstimateError):
        p_score_to_expected_goals(-0.1)


def test_name_join_exact_and_near_match() -> None:
    settings = TopscorersSettings()
    outcomes = {"Vinícius Júnior": 1.9, "Rodrygo": 3.0}
    # exact (normalized) match despite accents handled by ratio; near-match on accents
    p_exact = player("p1", "Rodrygo", _t(), Position.ATT)
    assert match_player_to_outcome(p_exact, outcomes, threshold=settings.name_match_threshold) == "Rodrygo"
    # near-match: book uses accents, our roster does not
    p_near = player("p2", "Vinicius Junior", _t(), Position.ATT)
    matched = match_player_to_outcome(p_near, outcomes, threshold=0.8)
    assert matched == "Vinícius Júnior"


def test_name_join_surname_containment() -> None:
    outcomes = {"V. van Dijk": 9.0, "Memphis": 4.0}
    p = player("p", "Virgil van Dijk", _t(), Position.DEF)
    assert match_player_to_outcome(p, outcomes, threshold=0.85) == "V. van Dijk"


def test_name_join_returns_none_when_no_match() -> None:
    outcomes = {"Some Other Guy": 2.0}
    p = player("p", "Lionel Messi", _t(), Position.ATT)
    assert match_player_to_outcome(p, outcomes, threshold=0.85) is None


def test_gk_never_fuzzy_or_surname_matched() -> None:
    """R8 MIS-JOIN GUARD: a keeper must NOT fuzzy/surname-grab an outfield scorer line.

    Reproduces the live failure: Joan Garcia (GK) grabbed Aleix Garcia (MID); Diogo Costa (GK)
    grabbed Diogo Jota. A GK may match ONLY an exact (normalized) label.
    """
    joan = player("g", "Joan Garcia", _t(), Position.GK)
    assert match_player_to_outcome(joan, {"Aleix Garcia": 9.0, "Dani Olmo": 3.0}, threshold=0.85) is None
    diogo = player("g2", "Diogo Costa", _t(), Position.GK)
    assert match_player_to_outcome(diogo, {"Diogo Jota": 4.0, "Bruno Costa": 15.0}, threshold=0.85) is None
    # an EXACT keeper label (if a book ever quotes one) still matches
    assert match_player_to_outcome(diogo, {"Diogo Costa": 50.0}, threshold=0.85) == "Diogo Costa"


def test_surname_containment_requires_compatible_forename() -> None:
    """A bare shared surname token alone must NOT win (the Garcia/Costa collision class)."""
    aleix = player("a", "Aleix Garcia", _t(), Position.MID)
    # different forename, same surname -> NO match
    assert match_player_to_outcome(aleix, {"Dani Garcia": 9.0}, threshold=0.85) is None
    # exact -> match
    assert match_player_to_outcome(aleix, {"Aleix Garcia": 9.0}, threshold=0.85) == "Aleix Garcia"
    # surname-only label still matches a full name (legitimate abbreviation)
    vvd = player("d", "Virgil van Dijk", _t(), Position.DEF)
    assert match_player_to_outcome(vvd, {"van Dijk": 9.0}, threshold=0.85) == "van Dijk"


def test_expected_matches_group_and_ko() -> None:
    p = player("p", "X", _t(), Position.ATT)
    assert expected_matches_in_phase(p, group_match_count=3) == 3.0
    assert expected_matches_in_phase(p, group_match_count=2) == 2.0  # mid-phase re-run
    # KO: advancement weight keyed by team iso3
    w = expected_matches_in_phase(p, advancement_weights={p.team.iso3: 0.62})
    assert math.isclose(w, 0.62)
    assert expected_matches_in_phase(p, advancement_weights={"ZZZ": 0.5}) == 0.0


def test_expected_matches_needs_an_input() -> None:
    with pytest.raises(GoalEstimateError):
        expected_matches_in_phase(player("p", "X", _t(), Position.ATT))


def test_per_match_market_vs_fallback_backend() -> None:
    settings = TopscorersSettings()
    p = player("p", "Star Striker", _t(), Position.ATT)
    snap = scorer_snapshot("M", {"Star Striker": 1.8})
    market = per_match_goal_rate(p, snap, fallback_prior=None, settings=settings)
    assert market.backend == "market"
    assert market.expected_goals > 0.0
    # no snapshot -> fallback prior, finite, flagged provisional
    fb = per_match_goal_rate(p, None, fallback_prior=0.25, settings=settings)
    assert fb.backend == "fbref_xg"
    assert math.isclose(fb.expected_goals, 0.25)
    # snapshot present but player not in book -> fallback (logged), still finite
    snap_other = scorer_snapshot("M", {"Someone Else": 1.8})
    fb2 = per_match_goal_rate(p, snap_other, fallback_prior=0.2, settings=settings)
    assert fb2.backend == "fbref_xg"
    assert math.isclose(fb2.expected_goals, 0.2)


def test_default_fallback_prior_is_position_aware() -> None:
    """No explicit prior -> a no-info keeper gets ~0; an ATT gets a real per-match prior (R8)."""
    settings = TopscorersSettings()
    gk = player("gk", "No Info Keeper", _t(), Position.GK)
    att = player("at", "No Info Striker", _t(), Position.ATT)
    deff = player("df", "No Info Def", _t(), Position.DEF)
    gk_est = per_match_goal_rate(gk, None, fallback_prior=None, settings=settings)
    att_est = per_match_goal_rate(att, None, fallback_prior=None, settings=settings)
    def_est = per_match_goal_rate(deff, None, fallback_prior=None, settings=settings)
    assert gk_est.expected_goals == 0.0  # no-info keeper -> ~0 (cannot manufacture a GK pick)
    assert att_est.expected_goals > def_est.expected_goals > gk_est.expected_goals


def test_expected_phase_goals_scales_by_matches() -> None:
    settings = TopscorersSettings()
    p = player("p", "Star Striker", _t(), Position.ATT)
    snap = scorer_snapshot("M", {"Star Striker": 1.8})
    est = expected_phase_goals(p, [snap], e_matches=3.0, fallback_prior=None, settings=settings)
    per_match = expected_phase_goals(p, [snap], e_matches=1.0, fallback_prior=None, settings=settings)
    assert math.isclose(est.expected_goals, per_match.expected_goals * 3.0)
    assert est.backend == "market"
    assert est.expected_matches == 3.0


# --------------------------------------------------------------------------- opponent-difficulty fix


def test_team_xg_share_scales_to_full_group_not_lambda_times_3() -> None:
    """The fix: a player matched in 1 of 3 BOOKED matches yields share * team_total, NOT lambda * 3.

    3 snapshots (all booked), but the player is in only the FIRST book (the easy opener). Team xG:
    priced (easy) opener 3.0, the two unmatched matches 1.0 + 1.0. xg_total = 5.0; team xG over the
    player's matched matches = 3.0. The player's priced lambda L is their goals vs the easy opener;
    their SHARE is L/3.0, applied to the 5.0 group total -> E[group] = L * (5/3), well BELOW the naive
    L * 3 (the old extrapolation of the easy opener to all 3 games).
    """
    settings = TopscorersSettings()
    p = player("p", "Star Striker", _t(), Position.ATT)
    snaps = [
        scorer_snapshot("M0", {"Star Striker": 2.0}),  # matched (easy opener), team xG 3.0
        scorer_snapshot("M1", {"Someone Else": 2.0}),  # booked but player NOT listed, team xG 1.0
        scorer_snapshot("M2", {"Someone Else": 2.0}),  # booked but player NOT listed, team xG 1.0
    ]
    lam = per_match_goal_rate(p, snaps[0], fallback_prior=None, settings=settings).expected_goals
    ctx = TeamXGContext(xg_by_snapshot_index=(3.0, 1.0, 1.0), xg_total=5.0)
    est = expected_phase_goals(
        p, snaps, e_matches=3.0, fallback_prior=None, settings=settings, team_xg=ctx
    )
    assert est.backend == "market"
    assert math.isclose(est.expected_goals, lam * (5.0 / 3.0), rel_tol=1e-12)
    assert est.expected_goals < lam * 3.0  # below the old "3x easy opener" extrapolation


def test_team_xg_all_priced_reduces_to_sum_no_op() -> None:
    """When the player is matched in matches spanning the whole group, E[group] == sum of his lambdas.

    sum(team xG over matched matches) == xg_total -> scale 1.0 (a no-op vs the plain priced sum).
    """
    settings = TopscorersSettings()
    p = player("p", "Star Striker", _t(), Position.ATT)
    # all 3 group matches booked AND the player is in each -> matched matches span the whole group
    snaps = [scorer_snapshot(f"M{i}", {"Star Striker": 2.0}) for i in range(3)]
    lam = per_match_goal_rate(p, snaps[0], fallback_prior=None, settings=settings).expected_goals
    ctx = TeamXGContext(xg_by_snapshot_index=(1.5, 1.5, 1.5), xg_total=4.5)  # matched sum == total
    est = expected_phase_goals(
        p, snaps, e_matches=3.0, fallback_prior=None, settings=settings, team_xg=ctx
    )
    # scale == 1.0 (matched sum 4.5 == total 4.5) -> sum of the 3 priced lambdas, no extrapolation
    assert math.isclose(est.expected_goals, lam * 3.0, rel_tol=1e-12)


def test_team_xg_no_priced_falls_back_to_prior_times_matches() -> None:
    """No matched market match -> prior * e_matches (unchanged); team_xg is irrelevant there."""
    settings = TopscorersSettings()
    p = player("p", "Unpriced Striker", _t(), Position.ATT)
    ctx = TeamXGContext(xg_by_snapshot_index=(), xg_total=4.0)
    est = expected_phase_goals(
        p, None, e_matches=3.0, fallback_prior=0.2, settings=settings, team_xg=ctx
    )
    assert est.backend == "fbref_xg"
    assert math.isclose(est.expected_goals, 0.2 * 3.0, rel_tol=1e-12)
    # a snapshot with no name match also falls back (still prior * matches)
    snap_other = scorer_snapshot("M", {"Someone Else": 2.0})
    ctx1 = TeamXGContext(xg_by_snapshot_index=(2.0,), xg_total=4.0)
    est2 = expected_phase_goals(
        p, [snap_other], e_matches=3.0, fallback_prior=0.2, settings=settings, team_xg=ctx1
    )
    assert est2.backend == "fbref_xg"
    assert math.isclose(est2.expected_goals, 0.2 * 3.0, rel_tol=1e-12)


def test_team_xg_scale_clamp_holds_on_near_zero_matched_xg() -> None:
    """A near-zero matched-match xG cannot explode the scale: it is capped at e_matches."""
    settings = TopscorersSettings()
    p = player("p", "Star Striker", _t(), Position.ATT)
    snap = scorer_snapshot("M", {"Star Striker": 2.0})
    lam = per_match_goal_rate(p, snap, fallback_prior=None, settings=settings).expected_goals
    # xg_total/matched = 4.0/0.01 = 400 -> clamped to e_matches (3.0)
    ctx = TeamXGContext(xg_by_snapshot_index=(0.01,), xg_total=4.0)
    est = expected_phase_goals(
        p, [snap], e_matches=3.0, fallback_prior=None, settings=settings, team_xg=ctx
    )
    assert math.isclose(est.expected_goals, lam * 3.0, rel_tol=1e-12)  # capped, not lam*400
    # and never below the sum of priced lambdas: a contracting team total (ratio < 1) clamps up to 1.0
    ctx_shrink = TeamXGContext(xg_by_snapshot_index=(5.0,), xg_total=2.0)
    est_floor = expected_phase_goals(
        p, [snap], e_matches=3.0, fallback_prior=None, settings=settings, team_xg=ctx_shrink
    )
    assert math.isclose(est_floor.expected_goals, lam, rel_tol=1e-12)  # scale floored at 1.0


def test_team_xg_misaligned_falls_back_to_legacy() -> None:
    """A TeamXGContext whose xg_by_snapshot_index length != snapshots is ignored (legacy path)."""
    settings = TopscorersSettings()
    p = player("p", "Star Striker", _t(), Position.ATT)
    snaps = [scorer_snapshot(f"M{i}", {"Star Striker": 2.0}) for i in range(2)]
    lam = per_match_goal_rate(p, snaps[0], fallback_prior=None, settings=settings).expected_goals
    bad = TeamXGContext(xg_by_snapshot_index=(1.0,), xg_total=3.0)  # length 1 != 2 snapshots
    est = expected_phase_goals(
        p, snaps, e_matches=3.0, fallback_prior=None, settings=settings, team_xg=bad
    )
    # legacy avg(matched)*e_matches: avg of two equal lambdas * 3 == lam * 3
    assert math.isclose(est.expected_goals, lam * 3.0, rel_tol=1e-12)


def test_tough_vs_easy_opener_rank_correctly() -> None:
    """Two identical priced lambdas: the team with the TOUGHER opener (lower priced xG share of a
    higher full-group total) outranks the easy-opener team after the fix.

    Easy-opener team: matched (easy) match xG 3.0, group total 5.0 -> scale 5/3 ~= 1.67.
    Tough-opener team: matched (tough) match xG 1.0, group total 5.0 -> scale clamped to e_matches=3.0.
    Same priced lambda L, so the tough-opener player ends higher (they took a larger share of an
    equally-scoring side against a tougher priced opponent).
    """
    settings = TopscorersSettings()
    easy = player("e", "Star Striker", team("EAS", "Easyland"), Position.ATT)
    tough = player("t", "Star Striker", team("TUF", "Toughland"), Position.ATT)
    snap = scorer_snapshot("M", {"Star Striker": 2.0})
    easy_ctx = TeamXGContext(xg_by_snapshot_index=(3.0,), xg_total=5.0)
    tough_ctx = TeamXGContext(xg_by_snapshot_index=(1.0,), xg_total=5.0)
    e_easy = expected_phase_goals(
        easy, [snap], e_matches=3.0, fallback_prior=None, settings=settings, team_xg=easy_ctx
    )
    e_tough = expected_phase_goals(
        tough, [snap], e_matches=3.0, fallback_prior=None, settings=settings, team_xg=tough_ctx
    )
    assert e_tough.expected_goals > e_easy.expected_goals


def test_legacy_path_unchanged_without_team_xg() -> None:
    """With NO team_xg context the aggregation is the legacy avg(matched rate) * E[matches]."""
    settings = TopscorersSettings()
    p = player("p", "Star Striker", _t(), Position.ATT)
    snaps = [scorer_snapshot(f"M{i}", {"Star Striker": 2.0}) for i in range(2)]
    lam = per_match_goal_rate(p, snaps[0], fallback_prior=None, settings=settings).expected_goals
    est = expected_phase_goals(p, snaps, e_matches=3.0, fallback_prior=None, settings=settings)
    # avg of two identical matched rates * 3 == lam * 3 (legacy behaviour, no team_xg)
    assert math.isclose(est.expected_goals, lam * 3.0, rel_tol=1e-12)
    assert est.backend == "market"


def _t():  # tiny helper to avoid importing the team fixture into a plain unit
    from scorito_contracts import TeamRef

    return TeamRef(iso3="BRA", display="Brazil", martj42_name="Brazil")
