# Data Contracts — wc-scorito-ai

> Status: **interfaces LOCKED for parallel work; field internals PROVISIONAL.** This is the
> single integration surface between packages. Implementation agents may ADD fields and propose
> changes, but must do so via an "Open contract decisions" note in their WP spec — they must not
> silently diverge. Pydantic v2. Lives in `packages/contracts/src/scorito_contracts/`.
> Everything below is copy-ready spec, not final code.

## Design rules

- `contracts` has **no heavy deps** (no pandas/penaltyblog). Pure pydantic + stdlib.
- Money/probabilities are `float` in [0,1]; scores are `int ≥ 0`.
- Models that flow between packages are `frozen=True` (immutable) unless they accumulate state.
- Every externally-sourced value that feeds the objective carries a `Provenance` (source + confidence).
- Team identity is **ISO-3166-1 alpha-3** (`NLD`, `USA`); names are display-only, resolved via crosswalk.

---

## 1. Enums (`enums.py`)

```python
class Position(str, Enum):           # Scorito multiplier classes
    GK = "GK"; DEF = "DEF"; MID = "MID"; ATT = "ATT"

class Phase(str, Enum):              # Scorito's 6 phases (group + 5 finalerondes)
    GROUP = "GROUP"; R32 = "R32"; R16 = "R16"; QF = "QF"; SF = "SF"; FINAL = "FINAL"

class Confidence(str, Enum):
    VERIFIED = "verified"            # confirmed from the in-app Scorito rules / primary source
    PROVISIONAL = "provisional"      # from third-party / inferred — optimizer must not silently trust

class MarketKey(str, Enum):
    H2H = "h2h"; H2H_3WAY = "h2h_3_way"; TOTALS = "totals"
    SPREADS = "spreads"; BTTS = "btts"; SCORER_ANYTIME = "player_goal_scorer_anytime"

class Region(str, Enum):
    EU = "eu"; UK = "uk"; US = "us"; AU = "au"

class GridSource(str, Enum):
    MARKET = "market"                # de-vigged odds inversion (primary)
    HISTORY = "history"              # penaltyblog Dixon-Coles fallback
    BLEND = "blend"
```

---

## 2. The objective: `ScoringRules` (`scoring.py`) — ⭐ the most important contract

Loaded from `config/scoring_rules.yaml`. **The optimizer refuses to run** (or runs with a loud
warning, configurable) if any value it depends on is `PROVISIONAL`. This is the structural mitigation
for risk R1. See [ADR-0005](adr/ADR-0005-rule-agnostic-objective.md).

```python
class RuleValue(BaseModel, frozen=True):
    value: float
    source: Confidence = Confidence.PROVISIONAL
    note: str = ""                   # e.g. "blog.scorito.com 2026-06-09" or "tip-site, disputed"

class MatchPhasePoints(BaseModel, frozen=True):
    exact: RuleValue                 # points for exact score
    toto: RuleValue                  # points for correct 1X2 only
    # stacking + closeness are GLOBAL flags below, applied per phase

class TopscorerPhase(BaseModel, frozen=True):
    count: RuleValue                 # how many topscorers selected this phase (group: 4 vs 6 DISPUTED)
    per_goal: dict[Position, RuleValue]   # GK/DEF/MID/ATT points per goal this phase

class ScoringRules(BaseModel, frozen=True):
    # --- match prediction ---
    match: dict[Phase, MatchPhasePoints]
    exact_and_toto_stack: RuleValue       # 1.0 = additive, 0.0 = take the higher (DISPUTED→default 0)
    closeness_tier: RuleValue | None = None  # if a partial-credit "close score" tier exists (DISPUTED)
    goal_difference_bonus: RuleValue | None = None
    # --- group standings ---
    standings_per_position: RuleValue     # e.g. 25, max 100/group
    # --- topscorers ---
    topscorers: dict[Phase, TopscorerPhase]
    assists_count: RuleValue              # default 0 (only goals score)
    # --- champion ---
    champion_bonus: RuleValue             # ~250, locked at group deadline
    # --- progression bonuses (existence DISPUTED) ---
    progression_bonus: dict[Phase, RuleValue] | None = None

    def provisional_fields(self, used: set[str]) -> list[str]: ...
    def assert_verified(self, used: set[str], strict: bool = True) -> None: ...
```

`config/scoring_rules.yaml` ships with the research's best-guess defaults, every value flagged
`provisional`, the disputed ones documented. Flipping to `verified` after the user pastes the
in-app rules is a data edit, not a code change.

---

## 3. Teams, fixtures, players (`schemas.py` + `crosswalk.py`)

```python
class TeamRef(BaseModel, frozen=True):
    iso3: str                        # canonical key, e.g. "NLD"
    display: str                     # "Netherlands"
    martj42_name: str                # exact string in martj42 CSVs (join key)
    elo_name: str | None = None      # exact string in the Elo dataset (join key)

class Match(BaseModel, frozen=True):
    match_id: str                    # stable id, e.g. "G_A_01" or odds-api event id
    phase: Phase
    group: str | None                # "A".."L" for group stage
    home: TeamRef                    # martj42 home (nominal; venue-driven, not advantage)
    away: TeamRef
    kickoff_utc: datetime
    neutral: bool                    # FALSE only for host home games (MEX/CAN/USA)
    venue: str | None = None

class FixtureDraw(BaseModel, frozen=True):
    matches: list[Match]             # all 72 group matches; KO matches appear once drawn
    groups: dict[str, list[TeamRef]] # "A" -> 4 teams

class Player(BaseModel, frozen=True):
    player_id: str                   # stable internal id
    display: str
    team: TeamRef
    position: Position               # drives the topscorer multiplier — high-stakes field (R8)
    position_source: Confidence = Confidence.PROVISIONAL
    is_penalty_taker: bool = False
    is_set_piece_taker: bool = False
```

`crosswalk.py` loads the committed static files (`data/static/team_crosswalk.csv`,
`player_crosswalk.csv`) and exposes `resolve_team(name) -> TeamRef`, `resolve_player(...) -> Player`.
Player crosswalk is built with OpenRouter (cheap model) + fuzzy match + manual review, then committed.

---

## 4. Odds + match probabilities (`schemas.py`)

```python
class OddsQuote(BaseModel, frozen=True):
    market: MarketKey
    bookmaker: str
    outcomes: dict[str, float]       # outcome label -> decimal odds

class OddsSnapshot(BaseModel, frozen=True):
    match_id: str
    pulled_at_utc: datetime          # for the late-refresh / audit trail
    region: Region
    quotes: list[OddsQuote]

class DevigResult(BaseModel, frozen=True):
    p_home: float; p_draw: float; p_away: float       # de-vigged 1X2, sum=1
    p_over_2_5: float
    method: str = "multiplicative"

class ScoreGrid(BaseModel, frozen=True):        # the universal modeling artifact
    match_id: str
    max_goals: int                   # grid is (max_goals+1) x (max_goals+1)
    matrix: list[list[float]]        # matrix[h][a] = P(home=h, away=a), sums to 1
    lambda_home: float | None        # fitted/inverted μ_home
    lambda_away: float | None
    rho: float | None
    source: GridSource
    provenance: list[str] = []       # bookmakers / model + params used (audit)

    # derived helpers (computed, not stored): home_draw_away(), p_over(t), p_exact(h,a), p_result()
```

`MatchProbabilityProvider` Protocol (in `match_model`, but the return type `ScoreGrid` is a contract):
`def grid(self, match: Match, odds: OddsSnapshot | None) -> ScoreGrid`.

---

## 5. The entry (`schemas.py`) — the deliverable

```python
class ScorelinePick(BaseModel, frozen=True):
    match_id: str
    home_goals: int; away_goals: int
    expected_points: float           # under the active ScoringRules
    grid_source: GridSource
    top_alternatives: list[tuple[int, int, float]] = []   # for the sanity panel

class TopscorerPick(BaseModel, frozen=True):
    phase: Phase
    player: Player
    expected_goals: float
    expected_points: float           # expected_goals * per_goal[position]

class ChampionPick(BaseModel, frozen=True):
    team: TeamRef
    p_champion: float                # from tournament MC (or market futures fallback)
    expected_points: float           # p_champion * champion_bonus
    ownership_estimate: float | None = None   # crowd proxy, if a contrarian objective is active

class Entry(BaseModel, frozen=True):
    created_utc: datetime
    phase: Phase                     # which phase this entry submits
    scorelines: list[ScorelinePick]  # 72 for GROUP
    topscorers: list[TopscorerPick]
    champion: ChampionPick | None    # set only for the GROUP submission
    # --- objective + audit ---
    objective: str                   # "ev_points" | "p_win" | "expected_rank"
    scoring_rules_digest: str        # hash of the ScoringRules used
    expected_total_points: float
    p_win_estimate: float | None = None
    entry_hash: str                  # sha256 of the canonical entry (reproducibility, R-REPRO)
    model_snapshot_ref: str          # path to the committed predicted-probabilities snapshot
```

`reproduce.py` writes the `Entry` + every `ScoreGrid` + the `ScoringRules` digest to
`docs/runs/<timestamp>/` and stamps `entry_hash` so results are auditable after the fact.

---

## 6. Validation (`backtest` returns; metrics live in `pb.metrics`)

```python
class CalibrationReport(BaseModel, frozen=True):
    dataset: str                     # "WC2022" | "EURO2024" | ...
    n_matches: int
    rps: float                       # primary metric (ordinal, Constantinou & Fenton)
    brier: float; log_loss: float
    reliability_bins: list[tuple[float, float, int]]   # (predicted, observed, n) for the diagram
    vs_market_rps: float | None      # baseline = de-vigged closing odds (proves/【dis】proves edge)

class RuleScoringResult(BaseModel, frozen=True):
    dataset: str
    scoring_rules_digest: str
    total_points: float              # entry scored against the ACTUAL Scorito rules on a past event
    per_component: dict[str, float]  # scorelines / standings / topscorers / champion
```

---

## Canonical schema summary (the join graph)

```
ScoringRules (config) ─────────────────────────┐
TeamRef ◄── crosswalk ◄── martj42/elo names     │ used by
   ▲                                            ▼
FixtureDraw ─► Match ─► OddsSnapshot ─► DevigResult ─► ScoreGrid ─┬─► ScorelinePick ─┐
                         (WP1)            (WP2)        (WP2)      │                  ├─► Entry (WP6)
Player ◄── crosswalk ◄── Wikipedia squads ──────────────────────┴─► TopscorerPick ─┤
ScoreGrid (all matches) ─► tournament MC (WP5) ─► ChampionPick ─────────────────────┘
Match + actual results ─► CalibrationReport / RuleScoringResult (WP7)
```

---

## 7. Refinements adopted from WP-spec drafting (apply when WP0 is implemented)

The parallel WP agents surfaced these; they are now part of the WP0 scope:

- **`GroupStandingProbs`** (new contract, produced by WP2, consumed by WP3/WP5/WP6):

  ```python
  class GroupStandingProbs(BaseModel, frozen=True):
      group: str                       # "A".."L"
      probs: dict[str, tuple[float, float, float, float]]  # iso3 -> (P1st,P2nd,P3rd,P4th), row sums to 1
      method: str                      # "enumerate" | "montecarlo"
      tiebreakers: list[str]           # the verified order from scoring_rules.yaml (audit)
      provenance: list[str] = []
  ```

- **`assert_verified` field-path scheme:** dotted strings (`"match.GROUP.exact"`,
  `"topscorers.GROUP.per_goal.ATT"`, `"champion_bonus"`) validated against a `KNOWN_RULE_PATHS`
  registry that raises on an unknown path (catches typos without coupling callers to an enum).
  With the verified `scoring_rules.yaml`, `assert_verified` now **passes** in `--strict-rules`.
- **Shared error base:** add `ScoritoError` in `contracts/errors.py`; package errors subclass it
  (`DataError`, `NetworkDisabledError`, `OddsBudgetExceededError`, `TeamResolutionError`,
  `PositionMappingError`, `RuleNotVerifiedError`, …). No silent failures.
- **`CalibrationReport` / `RuleScoringResult` live in `contracts`** (not `backtest`) so WP6 can also read them.
- **`positions.csv` carries a per-player confidence column** → populates `Player.position_source`
  (R8: a DEF goal ≈ 4× an ATT goal, so a mis-mapped position flips topscorer EV).
- **`ScoringRules.match` is materialized flat** (explicit per-phase exact/toto numbers — now verified)
  with a `derive_from_base()` loader helper for ergonomics; KO values follow exact=45·r, toto=30·r.
- **`Provenance` stays inline** (the `source`/`note` fields on `RuleValue`/`Player`), not a separate object.
