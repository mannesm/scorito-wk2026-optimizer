"""Canonical typed schemas that flow between packages.

These are the integration surface. Implementation packages reference these by name and must
not invent parallel types; new fields are added here (WP0) and the CONTRACTS_VERSION bumped.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from .enums import GridSource, Phase, Position

CONTRACTS_VERSION = "0.2.0"


class TeamRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    iso3: str  # canonical key, e.g. "NLD"
    display: str  # "Netherlands"
    martj42_name: str  # exact string in martj42 CSVs (join key)
    elo_name: str | None = None


class Match(BaseModel):
    model_config = ConfigDict(frozen=True)

    match_id: str
    phase: Phase
    group: str | None  # "A".."L" for the group stage
    home: TeamRef
    away: TeamRef
    kickoff_utc: datetime
    neutral: bool  # FALSE only for host home games (MEX/CAN/USA)
    venue: str | None = None


class FixtureDraw(BaseModel):
    model_config = ConfigDict(frozen=True)

    matches: tuple[Match, ...]
    groups: dict[str, tuple[TeamRef, ...]]  # "A" -> 4 teams


class Player(BaseModel):
    model_config = ConfigDict(frozen=True)

    player_id: str
    display: str
    team: TeamRef
    position: Position
    position_source: str = "provisional"  # "verified" | "provisional"
    is_penalty_taker: bool = False
    is_set_piece_taker: bool = False


class OddsQuote(BaseModel):
    model_config = ConfigDict(frozen=True)

    market: str
    bookmaker: str
    outcomes: dict[str, float]  # outcome label -> decimal odds (canonical labels; e.g. "Over"/"Under")
    point: float | None = None  # totals/handicap line (e.g. 2.5); None for 1X2 / scorer markets


class OddsSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    match_id: str
    pulled_at_utc: datetime
    region: str
    quotes: tuple[OddsQuote, ...]
    # Optional event metadata (the live odds carry it). Lets a knockout entry build its bracket
    # straight from the odds — no FixtureDraw needed. Default None = unknown (e.g. synthetic snapshots).
    home_team: str | None = None
    away_team: str | None = None
    commence_time: datetime | None = None


class DevigResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    p_home: float
    p_draw: float
    p_away: float
    p_over_2_5: float  # P(total goals > total_line); named for the canonical 2.5 line
    total_line: float = 2.5  # the actual O/U line de-vigged (markets serve 2.25/2.5/2.75)
    method: str = "multiplicative"


class ScoreGrid(BaseModel):
    """The universal modeling artifact: P(home=h, away=a) over a goal grid."""

    model_config = ConfigDict(frozen=True)

    match_id: str
    max_goals: int
    matrix: tuple[tuple[float, ...], ...]  # matrix[h][a], sums to 1
    lambda_home: float | None = None
    lambda_away: float | None = None
    rho: float | None = None
    source: GridSource = GridSource.MARKET
    provenance: tuple[str, ...] = ()

    def home_draw_away(self) -> tuple[float, float, float]:
        h = d = a = 0.0
        for i, row in enumerate(self.matrix):
            for j, p in enumerate(row):
                if i > j:
                    h += p
                elif i == j:
                    d += p
                else:
                    a += p
        return (h, d, a)

    def p_result(self) -> tuple[float, float, float]:
        return self.home_draw_away()

    def p_exact(self, home_goals: int, away_goals: int) -> float:
        if 0 <= home_goals < len(self.matrix) and 0 <= away_goals < len(self.matrix[home_goals]):
            return self.matrix[home_goals][away_goals]
        return 0.0

    def p_over(self, line: float = 2.5) -> float:
        return sum(
            p
            for i, row in enumerate(self.matrix)
            for j, p in enumerate(row)
            if (i + j) > line
        )

    def total_mass(self) -> float:
        return sum(p for row in self.matrix for p in row)


class GroupStandingProbs(BaseModel):
    model_config = ConfigDict(frozen=True)

    group: str
    probs: dict[str, tuple[float, float, float, float]]  # iso3 -> (P1,P2,P3,P4)
    method: str = "enumerate"
    tiebreakers: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()


# ---- the entry (the deliverable) --------------------------------------------


class ScorelinePick(BaseModel):
    model_config = ConfigDict(frozen=True)

    match_id: str
    home_goals: int
    away_goals: int
    expected_points: float
    grid_source: GridSource = GridSource.MARKET
    top_alternatives: tuple[tuple[int, int, float], ...] = ()


class TopscorerPick(BaseModel):
    model_config = ConfigDict(frozen=True)

    phase: Phase
    player: Player
    expected_goals: float
    expected_points: float


class ChampionPick(BaseModel):
    model_config = ConfigDict(frozen=True)

    team: TeamRef
    p_champion: float
    expected_points: float
    ownership_estimate: float | None = None


class Entry(BaseModel):
    model_config = ConfigDict(frozen=True)

    created_utc: datetime
    phase: Phase
    scorelines: tuple[ScorelinePick, ...]
    topscorers: tuple[TopscorerPick, ...]
    champion: ChampionPick | None = None
    objective: str = "expected_rank"  # "ev_points" | "expected_rank" | "p_win"
    scoring_rules_digest: str = ""
    expected_total_points: float = 0.0
    p_win_estimate: float | None = None
    entry_hash: str = ""
    model_snapshot_ref: str = ""


# ---- validation reports ------------------------------------------------------


class CalibrationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset: str
    n_matches: int
    rps: float
    brier: float = 0.0
    log_loss: float = 0.0
    reliability_bins: tuple[tuple[float, float, int], ...] = ()
    vs_market_rps: float | None = None  # MARKET RPS over the market-covered subset
    # MODEL RPS over the SAME market-covered subset (the paired partner of vs_market_rps). Both are
    # over identical match_ids so (rps_market_subset − vs_market_rps) is a fair paired delta; None when
    # no market baseline was supplied. (Build A)
    rps_market_subset: float | None = None


class RuleScoringResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset: str
    scoring_rules_digest: str
    total_points: float
    per_component: dict[str, float] = Field(default_factory=dict)
