"""E[goals | phase] per player — market-primary, FBref/prior fallback.

PRIMARY (anytime-goalscorer market): the anytime-scorer book quotes one YES decimal price per
player (outcome label = player display name -> decimal odds). Anytime-scorer is an INDEPENDENT
YES/NO market per player — these are NOT mutually-exclusive outcomes, so the squad's YES legs sum to
~3 (the team's expected goals), NOT 1. We therefore must NOT normalize across players (that would
crush every player's E[goals] by ~3x and crash on sparse books where a single YES > 1.0).

Exact per-player 2-outcome de-vig needs the NO leg, which The Odds API does not provide (YES prices
only). We approximate by removing a single per-leg bookmaker margin: each leg's implied YES = 1/odds
carries ~a few % vig, so ``p = (1/odds_yes) / (1 + anytime_leg_overround)`` (default 6%, in config).
We then CLAMP p to ``[0, anytime_p_clamp_max]`` (default 0.95) so the ``-ln(1 - p)`` inversion never
blows up on a short/sparse book. The result is P(player scores >=1 in that match), per player,
independent of the others.

P(>=1) -> E[goals/match] GOTCHA (WP4 §4, AC#6): Scorito counts EVERY goal, not just the first, so EV
must use lambda_player = -ln(1 - p), NOT p itself. Using p directly understates prolific scorers and
flattens the ranking — a correctness trap. We invert the Poisson tail P(>=1) = 1 - exp(-lambda).

PHASE AGGREGATION (opponent-difficulty-aware): a player's matched per-match lambda prices ONLY the
opponent(s) of the match(es) that carry a scorer book — this far from kickoff that is each team's
matchday-1 match. Naively multiplying that rate by E[matches] extrapolates the (often easy) opener's
difficulty to every phase match, inflating easy-opener teams ("3x Curacao"). Instead we estimate the
player's SHARE of the team's goals in the priced match(es) and apply it to the team's ACTUAL phase
goal total (which already reflects the tougher unpriced opponents):

    share_p   = sum(player matched lambdas) / team_xg_matched_sum     (priced-match goal share)
    E[group]  = share_p * team_xg_total = sum(player matched lambdas) * (xg_total / xg_matched_sum)

where ``team_xg_matched_sum`` / ``team_xg_total`` are the team's OWN expected goals (from the
de-vigged market grids: a side's grid lambda is its xG that match) summed over the priced match(es)
and over ALL its phase matches respectively, supplied via ``TeamXGContext`` (the orchestration layer
extracts it from the grids — ``scorito_topscorers`` never imports orchestration). When ALL of the
team's matches are priced, ``xg_total == xg_matched_sum`` and this REDUCES to the plain sum of the
priced lambdas (no change / no-op). With NO TeamXGContext we fall back to the legacy
``avg(matched rate) * E[matches]``; with NO matched market match at all we use the prior path scaled
by E[matches]. The scale factor ``xg_total / xg_matched_sum`` is CLAMPED to ``[1.0, E[matches]]`` so a
near-zero priced-match xG cannot explode it and it can never fall below the sum of the priced lambdas.

FALLBACK (no scorer odds): an explicit, low-confidence per-player prior E[goals/match] (e.g. a club
xG/90 + minutes proxy owned by WP1, or a position/strength prior). Players with no prior get the
configured default. Fallbacks are logged, never silently dropped.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

import structlog
from scorito_contracts import Confidence, OddsQuote, OddsSnapshot, Player, Position

from .config import TopscorersSettings, get_topscorers_settings
from .errors import GoalEstimateError
from .types import GoalEstimate, TeamXGContext

log = structlog.get_logger(__name__)

# The anytime-goalscorer market key (MarketKey.SCORER_ANYTIME).
SCORER_ANYTIME = "player_goal_scorer_anytime"

_EPS = 1e-12


# --------------------------------------------------------------------------- de-vig


def devig_anytime_scorer(
    quote: OddsQuote, *, settings: TopscorersSettings | None = None
) -> dict[str, float]:
    """De-vig an anytime-scorer YES book into P(scores >=1 in match), INDEPENDENTLY per player.

    Anytime-scorer is an independent YES/NO market per player (squad YES legs sum to ~3, not 1) — we
    do NOT normalize across players. We remove a single per-leg margin: implied YES = 1/odds, then
    ``p = (1/odds) / (1 + anytime_leg_overround)``, then clamp to ``[0, anytime_p_clamp_max]`` so the
    downstream ``-ln(1 - p)`` inversion never blows up. Exact per-leg de-vig would need the NO odds,
    which The Odds API does not provide. Returns {player_name: p_score}.
    """
    settings = settings or get_topscorers_settings()
    if not quote.outcomes:
        raise GoalEstimateError(
            f"Anytime-scorer quote from {quote.bookmaker!r} has no outcomes to de-vig."
        )
    margin = 1.0 + settings.anytime_leg_overround
    clamp = settings.anytime_p_clamp_max
    out: dict[str, float] = {}
    for name, dec_odds in quote.outcomes.items():
        if dec_odds <= 1.0:
            raise GoalEstimateError(
                f"Non-sensical decimal odds {dec_odds!r} for scorer {name!r} (must be > 1.0)."
            )
        p = (1.0 / dec_odds) / margin  # independent per-leg margin removal (no cross-player norm)
        out[name] = min(max(p, 0.0), clamp)  # clamp so -ln(1-p) is finite on sparse books
    return out


def p_score_to_expected_goals(p_score: float) -> float:
    """Invert P(>=1 goal) = 1 - exp(-lambda) -> lambda (player E[goals/match]).

    AC#6 / §4 gotcha: returns ``-ln(1 - p)``, NOT ``p``. Monotone increasing on [0, 1).
    """
    if not 0.0 <= p_score < 1.0:
        if math.isclose(p_score, 0.0, abs_tol=_EPS):
            return 0.0
        raise GoalEstimateError(
            f"p_score must be in [0, 1) to invert the Poisson tail; got {p_score!r}."
        )
    return -math.log(1.0 - p_score)


# --------------------------------------------------------------------------- name join


def _normalize(name: str) -> str:
    return " ".join(name.strip().lower().split())


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalize(a), _normalize(b)).ratio()


def match_player_to_outcome(
    player: Player, outcomes: Mapping[str, float], *, threshold: float
) -> str | None:
    """Resolve a player to an anytime-scorer outcome label (exact, then guarded fuzzy).

    Handles the join between Player.display and the book's scorer labels (which often differ in
    accents / surname-only). Returns the matched outcome key, or None if nothing clears `threshold`.

    R8 MIS-JOIN GUARD: anytime-scorer books do NOT list goalkeepers (keepers aren't quoted to score),
    so ANY non-exact match for a GK is a name collision — e.g. "Joan Garcia" (GK) fuzzily grabbing
    "Aleix Garcia" (outfield MID), or "Diogo Costa" (GK) grabbing "Diogo Jota". Such a spurious line
    x the 4x GK multiplier topped the live slate. We therefore allow ONLY an exact (normalized) match
    for a goalkeeper and never fuzzy/surname-match a GK. We also tighten surname-containment so a bare
    shared surname token alone cannot win — the forename must be compatible too.
    """
    is_gk = player.position is Position.GK
    norm_player = _normalize(player.display)
    # exact (normalized) first — the only path allowed for a GK
    for label in outcomes:
        if _normalize(label) == norm_player:
            return label
    if is_gk:
        # never fuzzy/surname-match a keeper to an outfield scorer line (R8 mis-join guard)
        return None

    # fuzzy: best ratio above threshold; surname containment requires a compatible forename too
    best_label: str | None = None
    best_score = 0.0
    player_tokens = norm_player.split()
    player_surname = player_tokens[-1] if player_tokens else ""
    player_forename = player_tokens[0] if len(player_tokens) > 1 else ""
    for label in outcomes:
        norm_label = _normalize(label)
        score = _similarity(norm_player, norm_label)
        label_tokens = norm_label.split()
        # surname-containment bump ONLY when the surname matches AND the forename is compatible
        # (shares the label's forename, or the label is surname-only). A bare shared surname token is
        # NOT enough — that is exactly the "Garcia"/"Costa" collision class.
        if player_surname and (player_surname == norm_label or player_surname in label_tokens):
            label_forename = label_tokens[0] if len(label_tokens) > 1 else ""
            forename_ok = (
                not label_forename  # label is surname-only ("van Dijk")
                or not player_forename  # candidate is surname-only
                or label_forename == player_forename
                or label_forename.startswith(player_forename[0])  # "V. van Dijk" vs "Virgil"
            )
            if forename_ok:
                score = max(score, threshold)
        if score > best_score:
            best_score, best_label = score, label
    if best_label is not None and best_score >= threshold:
        return best_label
    return None


# --------------------------------------------------------------------------- per-match rate


def _n_scorer_books(snapshot: OddsSnapshot) -> int:
    return sum(1 for q in snapshot.quotes if q.market == SCORER_ANYTIME)


def _aggregate_scorer_outcomes(
    snapshot: OddsSnapshot, settings: TopscorersSettings
) -> dict[str, float]:
    """Merge the scorer-anytime books in a snapshot to ONE outcomes map (price per player).

    ``scorer_aggregation="median"`` (default) takes the MEDIAN YES price per player across every book
    in the snapshot — robust to a single outlier book (the R32 audit found one: 4.40 vs 5.95 median).
    ``"first"`` reproduces the legacy single-book behaviour. A single-book snapshot is identical either
    way, so existing single-quote callers are unaffected.
    """
    quotes = [q for q in snapshot.quotes if q.market == SCORER_ANYTIME]
    if not quotes:
        return {}
    if settings.scorer_aggregation == "first":
        return dict(quotes[0].outcomes)
    by_label: dict[str, list[float]] = {}
    for q in quotes:
        for label, price in q.outcomes.items():
            by_label.setdefault(label, []).append(price)
    return {label: statistics.median(prices) for label, prices in by_label.items()}


def per_match_goal_rate(
    player: Player,
    snapshot: OddsSnapshot | None,
    *,
    fallback_prior: float | None,
    settings: TopscorersSettings,
) -> GoalEstimate:
    """E[goals/match] for one player in one match: market-primary, prior-fallback.

    Returns a ``GoalEstimate`` whose ``expected_matches`` is left at 1.0 (a single match); the phase
    aggregator scales by E[matches]. backend == "market" when the player was matched to an
    anytime-scorer quote, else "fbref_xg" (the prior path).
    """
    if snapshot is not None:
        merged = _aggregate_scorer_outcomes(snapshot, settings)
        if merged:
            quote = OddsQuote(
                market=SCORER_ANYTIME,
                bookmaker=f"aggregate:{settings.scorer_aggregation}",
                outcomes=merged,
            )
            p_book = devig_anytime_scorer(quote, settings=settings)
            label = match_player_to_outcome(
                player, merged, threshold=settings.name_match_threshold
            )
            if label is not None:
                lam = p_score_to_expected_goals(p_book[label])
                return GoalEstimate(
                    expected_goals=lam,
                    backend="market",
                    confidence=Confidence.VERIFIED,
                    note=(
                        f"matched odds outcome {label!r} "
                        f"({settings.scorer_aggregation} of {_n_scorer_books(snapshot)} book(s))"
                    ),
                )
            log.info(
                "scorer_odds_unmatched",
                player=player.display,
                team=player.team.iso3,
                match_id=snapshot.match_id,
                reason="no name match in anytime-scorer book -> fallback prior",
            )
    # fallback path: explicit per-player prior if supplied, else a POSITION-AWARE default so a
    # no-info backup keeper -> ~0 and cannot be manufactured into a pick by the GK multiplier (R8).
    if fallback_prior is not None:
        prior = fallback_prior
    else:
        prior = settings.prior_for_position(player.position.value)
    if prior < 0.0:
        raise GoalEstimateError(f"Fallback prior for {player.display!r} is negative: {prior!r}.")
    log.info(
        "goal_rate_fallback",
        player=player.display,
        team=player.team.iso3,
        prior=prior,
        had_snapshot=snapshot is not None,
    )
    return GoalEstimate(
        expected_goals=prior,
        backend="fbref_xg",
        confidence=Confidence.PROVISIONAL,
        note="fallback prior (no market quote)",
    )


# --------------------------------------------------------------------------- phase aggregation


def expected_matches_in_phase(
    player: Player,
    *,
    group_match_count: int | None = None,
    advancement_weights: Mapping[str, float] | None = None,
) -> float:
    """E[matches the player's team plays in this phase].

    GROUP: the team's number of scheduled (remaining) group matches — pass it in (do NOT hardcode 3;
    mid-phase re-runs see fewer). KO: sum of P(team plays each round in this phase), passed via
    ``advancement_weights`` keyed by team iso3. Exactly one of the two must be supplied.
    """
    if group_match_count is not None:
        if group_match_count < 0:
            raise GoalEstimateError(f"group_match_count must be >= 0; got {group_match_count}.")
        return float(group_match_count)
    if advancement_weights is not None:
        return float(advancement_weights.get(player.team.iso3, 0.0))
    raise GoalEstimateError(
        "expected_matches_in_phase needs either group_match_count or advancement_weights."
    )


def _phase_scale(xg_total: float, xg_matched_sum: float, e_matches: float) -> float:
    """Opponent-difficulty scale = clamp(xg_total / xg_matched_sum, [1.0, e_matches]).

    ``xg_matched_sum`` is the team's own xG over exactly the matches where THIS player name-matched a
    scorer book; ``xg_total`` is the team's own xG over ALL its phase matches. The ratio scales the
    player's priced-match rate to the team's full-phase difficulty (his goal SHARE is held fixed; only
    the team total it is applied to changes). It is clamped to ``[1.0, e_matches]`` so a near-zero
    matched xG cannot explode it, and so the scaled E[group] never drops below the sum of his priced
    lambdas (scale >= 1.0). A non-positive ``xg_matched_sum`` cannot define a share -> no scaling (1.0).
    """
    if xg_matched_sum <= 0.0:
        return 1.0
    raw = xg_total / xg_matched_sum
    upper = max(1.0, e_matches)  # never below 1.0 even if e_matches < 1 (e.g. a KO weight)
    return min(max(raw, 1.0), upper)


def expected_phase_goals(
    player: Player,
    snapshots: Sequence[OddsSnapshot] | None,
    *,
    e_matches: float,
    fallback_prior: float | None,
    settings: TopscorersSettings,
    team_xg: TeamXGContext | None = None,
) -> GoalEstimate:
    """E[goals | phase], opponent-difficulty-aware when ``team_xg`` is supplied.

    ``snapshots`` are the player's team's phase matches that carry an anytime-scorer book. For each
    snapshot where the player name-matches, his matched per-match lambda is the market estimate of his
    goals in THAT match (he may match only some of the team's booked matches — typically the MD1 one).

    MARKET path with ``team_xg`` (the fix): E[group] = sum(matched lambdas) * scale, where
    ``scale = clamp(xg_total / sum(team xG over the player's OWN matched matches), [1.0, e_matches])``.
    ``team_xg.xg_by_snapshot_index`` is the team's xG per match aligned 1:1 to ``snapshots``, so the
    denominator sums team xG over exactly the matches the player was priced in. This estimates the
    player's SHARE of the team's goals from his priced match(es) and applies it to the team's ACTUAL
    phase goal total (which reflects the tougher unpriced opponents) — instead of extrapolating the
    priced opponent's difficulty to every match. When the player's matched matches already span the
    team's whole phase, ``sum(matched team xG) == xg_total`` so scale == 1.0 and E[group] == sum of his
    priced lambdas (a no-op). A misaligned ``xg_by_snapshot_index`` (length != snapshots) is ignored
    (the legacy path is used) rather than silently mis-indexing.

    MARKET path WITHOUT ``team_xg``: average the matched per-match rate over the matched snapshots and
    multiply by ``e_matches`` (the previous behaviour, kept for callers that cannot supply team xG).

    NO matched market match: the prior path scaled by ``e_matches`` (unchanged).
    """
    if snapshots:
        market_rates: list[float] = []
        matched_team_xg: list[float] = []  # team xG aligned to the snapshots the player matched in
        xg_aligned = (
            team_xg is not None
            and len(team_xg.xg_by_snapshot_index) == len(snapshots)
        )
        for idx, snap in enumerate(snapshots):
            est = per_match_goal_rate(
                player, snap, fallback_prior=fallback_prior, settings=settings
            )
            if est.backend == "market":
                market_rates.append(est.expected_goals)
                if xg_aligned:
                    assert team_xg is not None  # narrowed by xg_aligned
                    matched_team_xg.append(team_xg.xg_by_snapshot_index[idx])
        if market_rates:
            matched_lambda_sum = sum(market_rates)
            if xg_aligned:
                assert team_xg is not None  # narrowed by xg_aligned
                scale = _phase_scale(team_xg.xg_total, sum(matched_team_xg), e_matches)
                e_group = matched_lambda_sum * scale
                note = (
                    f"share of {len(market_rates)} priced match(es) x phase xG "
                    f"(scale={scale:.3f})"
                )
            else:
                # legacy: no aligned team-xG context -> avg matched rate * E[matches]
                e_group = (matched_lambda_sum / len(market_rates)) * e_matches
                note = f"avg of {len(market_rates)} matched match(es) x E[matches]"
            return GoalEstimate(
                expected_goals=e_group,
                backend="market",
                confidence=Confidence.VERIFIED,
                expected_matches=e_matches,
                note=note,
            )
    # no matched market match: prior path scaled by E[matches]
    prior_est = per_match_goal_rate(
        player, None, fallback_prior=fallback_prior, settings=settings
    )
    return GoalEstimate(
        expected_goals=prior_est.expected_goals * e_matches,
        backend=prior_est.backend,
        confidence=prior_est.confidence,
        expected_matches=e_matches,
        note=prior_est.note,
    )
