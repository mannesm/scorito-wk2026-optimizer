"""TopscorersSettings — pydantic-settings, env-overridable.

The R8 guard has two layers that stop the high position multiplier from selecting a non-scoring
keeper or a noisy-lined defender: ``exclude_positions`` (GK by default — a keeper topscorer is never
correct) and POSITION-AWARE floors ``min_expected_goals_by_position`` (DEF needs a much higher
E[goals | phase] floor than MID/ATT). A candidate that is excluded or below its position floor is
dropped from selection and flagged in the ranking table. ``min_expected_goals_phase`` is the
last-resort floor for a position not in the per-position dict. ``max_candidates_per_team`` gives the
default diversification cap. ``strict_provisional`` decides whether a provisional rule / position
source RAISES (gate) or merely WARNS.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

# Position-aware fallback prior E[goals/match] for no-quote players (no info from the market).
# A no-info backup keeper -> ~0 so the 4x GK multiplier cannot manufacture a degenerate pick (R8).
# Tuned so a no-quote keeper (0.0) is dropped by the floor while a no-quote ATT survives.
DEFAULT_FALLBACK_PRIOR_BY_POSITION: dict[str, float] = {
    "GK": 0.0,
    "DEF": 0.03,
    "MID": 0.06,
    "ATT": 0.12,
}

# Position-aware R8 floors: minimum E[goals | phase] a candidate of each position must clear to be
# selectable. DEF scorer-odds are noisier (a defender at the same E[goals] as a striker has 4x the
# EV via the multiplier), so DEF needs a much higher real-goals floor than MID/ATT. GK is handled by
# `exclude_positions` below (a GK topscorer pick is essentially never correct: keepers don't score in
# open play and shootout penalties don't count), but a high GK floor is kept as defence-in-depth.
DEFAULT_MIN_EXPECTED_GOALS_BY_POSITION: dict[str, float] = {
    "GK": 99.0,   # effectively unreachable; GK is also in exclude_positions by default
    "DEF": 0.45,  # a real, repeated DEF goal threat over the phase (penalty/set-piece takers)
    "MID": 0.20,
    "ATT": 0.15,
}

# Positions excluded from selection entirely by default (R8). A GK topscorer pick is never correct.
DEFAULT_EXCLUDE_POSITIONS: tuple[str, ...] = ("GK",)


class TopscorersSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TOPSCORERS_", env_file=".env", extra="ignore", env_file_encoding="utf-8"
    )

    # --- R8 guard: a real E[goals] floor over the phase (drops degenerate high-multiplier picks) ---
    # Position-aware floors: a DEF needs a much higher real-goals floor than MID/ATT because the 4x
    # multiplier amplifies noisy/novelty DEF & GK scorer odds into slate-topping EV. KEEP THE EDGE: a
    # penalty/set-piece-taking DEF with strong scorer odds still clears the (higher) DEF floor.
    min_expected_goals_by_position: dict[str, float] = dict(DEFAULT_MIN_EXPECTED_GOALS_BY_POSITION)
    # Last-resort floor for a position absent from the dict above.
    min_expected_goals_phase: float = 0.15
    # Positions excluded from selection entirely (R8). GK by default — a keeper topscorer is never
    # correct (no open-play goals; shootout pens don't count). Configurable / can be emptied.
    exclude_positions: tuple[str, ...] = DEFAULT_EXCLUDE_POSITIONS

    # --- selection / diversification ---
    max_candidates_per_team: int = 3  # default: don't take the whole slate from one team
    enforce_team_diversification: bool = True
    # Out-list: player_ids excluded from selection entirely (injuries / suspensions). KO rounds have
    # NO replacement for a removed pick, so a wrong availability call costs the whole round at zero.
    # Env: TOPSCORERS_EXCLUDE_PLAYER_IDS='["MAR_x","FRA_y"]'.
    exclude_player_ids: tuple[str, ...] = ()
    # Scorer-odds aggregation across the books in a snapshot: "median" (robust to one outlier book)
    # or "first" (legacy: first book only). Median is the default after the R32 single-book audit.
    scorer_aggregation: str = "median"

    # --- fallback policy ---
    use_fallback: bool = True  # estimate non-quoted players via the position/strength prior
    # Position-aware default prior (E[goals/match]) for no-quote players: a no-info keeper -> ~0 so
    # the high GK multiplier cannot pick a non-scoring backup (R8). Override per position via env.
    fallback_prior_by_position: dict[str, float] = dict(DEFAULT_FALLBACK_PRIOR_BY_POSITION)
    # Last-resort default if a position is absent from the dict above (should not happen for GK/DEF/MID/ATT).
    fallback_prior_default: float = 0.06

    # --- anytime-scorer market de-vig ---
    # Anytime-goalscorer is an INDEPENDENT YES/NO market per player; squad YES legs sum to ~3, not 1.
    # The Odds API gives YES prices only (no NO leg), so exact 2-outcome de-vig is impossible — we
    # remove a per-leg margin via this single configurable factor: p = (1/odds_yes)/(1+overround).
    anytime_leg_overround: float = 0.06
    # Clamp the de-vigged YES so -ln(1-p) never blows up on a sparse/short book.
    anytime_p_clamp_max: float = 0.95

    # --- the EDGE flag thresholds ---
    edge_positions: tuple[str, ...] = ("GK", "DEF", "MID")  # the under-picked high-multiplier classes
    edge_min_expected_points: float = 0.0  # only flag candidates that clear the floor + this EV

    # --- provisional gate (refuse vs warn) ---
    strict_provisional: bool = False

    # --- name-join fuzzy threshold (0..1; 1.0 == exact) ---
    name_match_threshold: float = 0.85

    # --- curated penalty / set-piece E[goals] fold-in (the no-market pick-driver, ADR-0013) ---
    # When a player has NO anytime-scorer market price (the E[goals] is MODEL-FALLBACK) AND is a
    # VERIFIED national-curated penalty taker (a penalty_takers.csv row), we ADD an explicit penalty
    # E[goals] term so a no-market penalty-taking DEF/MID can enter the slate:
    #   pen_e_goals = team_expected_pens_per_match * p_taker * conversion * n_phase_matches
    # When a market price EXISTS for the player, we DO NOT add (the line already prices the penalty;
    # double-count suppression, ADR-0011). team_expected_pens_per_match can later be team-specific.
    enable_penalty_foldin: bool = True
    # BASE team-level E[penalties awarded per match] for an AVERAGE team (a tunable prior). When a
    # per-team rate map is supplied (computed from the market grids' attacking dominance), this `base`
    # is SCALED per team: a team that attacks more wins more penalties (team_attack / mean_attack),
    # clamped to [pen_rate_scale_floor, pen_rate_scale_cap]. With NO map, this flat value is used for
    # every team (the v1 prior). TUNABLE: base/floor/cap are all overridable via env. CAVEAT (v1): the
    # attacking-dominance proxy ignores opponent fouling propensity and referee tightness, which also
    # drive penalties awarded — those are not modeled here.
    team_expected_pens_per_match: float = 0.25  # base (avg-team) E[penalties awarded per match]
    # Clamp on the per-team scale factor (team_attack / mean_attack): floor stops a very weak team's
    # rate collapsing to ~0 (set-piece/foul penalties still happen); cap stops a dominant team's rate
    # running away. ~0.4..2.0 keeps the scaled rate in a sane band around the 0.25 base.
    pen_rate_scale_floor: float = 0.4
    pen_rate_scale_cap: float = 2.0
    # The set-piece (open-play) secondary contribution for a TRUSTED aerial threat is a SMALL fraction
    # of the SAME player's penalty term, so it is STRICTLY less than a penalty contribution and can
    # never flip a non-penalty-taker above an equal-base penalty taker. Only applied when the player is
    # a set-piece taker with TRUSTED measured setpiece_goals >= the floor below.
    setpiece_secondary_fraction: float = 0.3  # < 1.0 so set-piece add < the penalty add
    setpiece_secondary_min_goals: float = 2.0  # TRUSTED measured setpiece_goals floor for the secondary
    # Reference taker probability used for a SET-PIECE-ONLY player's secondary term (no penalty p_taker
    # exists for them). Kept at the BACKUP level so a set-piece-only add can never reach a primary
    # penalty taker's contribution. When the player is ALSO a penalty taker, the secondary references
    # THEIR OWN penalty term instead (so it is always a strict fraction of their penalty contribution).
    setpiece_ref_p_taker: float = 0.20

    def prior_for_position(self, position: str) -> float:
        """The fallback E[goals/match] prior for a position (position-aware; R8)."""
        return self.fallback_prior_by_position.get(position, self.fallback_prior_default)

    def floor_for_position(self, position: str) -> float:
        """The minimum E[goals | phase] a candidate of this position must clear (position-aware R8)."""
        return self.min_expected_goals_by_position.get(position, self.min_expected_goals_phase)

    def is_excluded(self, position: str) -> bool:
        """Whether this position is excluded from selection entirely (R8; GK by default)."""
        return position in self.exclude_positions


@lru_cache
def get_topscorers_settings() -> TopscorersSettings:
    return TopscorersSettings()
