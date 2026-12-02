# WP2 — match_model (`scorito_match_model`)

**Tier:** foundation · **Deadline relevance:** Produces the universal per-match `ScoreGrid` that every downstream pick depends on; the group-stage entry (deadline **Thu 11 Jun 2026 21:00 CET**) cannot be built without it. · **Depends on:** [WP0 contracts](WP0-contracts.md) (types + enums + errors), [WP1 data](WP1-data.md) (`OddsSnapshot`, `FixtureDraw`, historical results for the fallback fit).

> Status: **PROVISIONAL.** Technical choices below are the planning default. The per-package
> implementation/research agent may override anything not marked **LOCKED**, but must do so via an
> "Open contract decisions" note (see [03-data-contracts](../03-data-contracts.md) design rules) and
> must not silently diverge from the shared types.
>
> Grounding: [00-decision-log](../00-decision-log.md), [01-research-brief](../01-research-brief.md)
> (§3 stack, §4 methodology, §7 risks R5/R7), [02-repo-skeleton](../02-repo-skeleton.md) (this package),
> [03-data-contracts](../03-data-contracts.md) (`ScoreGrid`, `DevigResult`, `MatchProbabilityProvider`),
> [ADR-0003 market-anchored-primary](../adr/ADR-0003-market-anchored-primary.md).

---

## 1. Scope — does / does NOT

### Does

- **De-vig** live odds: take a `OddsSnapshot` containing 1X2 (`h2h_3_way` or `h2h`) + O/U 2.5 (`totals`)
  and produce a `DevigResult` with `p_home/p_draw/p_away` (sum=1) and `p_over_2_5`, using **multiplicative**
  de-vig wrapping `pb.implied`. (R5: no power/Shin tuning.)
- **Invert** the de-vigged probabilities to a goal model: solve for `(lambda_home, lambda_away)` via the
  supremacy/total reparametrization (`sup = λ−μ`, `tot = λ+μ`) with a numerical solve, applying a
  **single globally-fixed Dixon-Coles ρ** (~−0.13). (R7: ρ is fixed, never freed per match.)
- **Build** the `(max_goals+1) × (max_goals+1)` `ScoreGrid` (`source = GridSource.MARKET`) whose entries
  sum to 1 and that reproduces the input de-vigged 1X2 + P(over 2.5) within tolerance.
- **History fallback**: fit a `penaltyblog` `DixonColesGoalModel` on `martj42/international_results` with
  `dixon_coles_weights` time-decay + correct `neutral_venue` handling, producing a `ScoreGrid`
  (`source = GridSource.HISTORY`) **only for matches with no usable market** (marketless / illiquid).
- **Group-standings probabilities**: from the 6 group-stage match grids, compute
  `P(team finishes 1st/2nd/3rd/4th)` by enumerating/simulating group outcomes under the WC2026
  tiebreakers (tiebreaker order is a parameter).
- Expose the `MatchProbabilityProvider` Protocol returning `ScoreGrid`, with the two backends
  (market primary / history fallback) hidden behind it.

### Does NOT

- Does **not** pick scorelines, compute Scorito expected points, or read `ScoringRules` — that is
  [WP3 scorelines](WP3-scorelines.md). This package is objective-agnostic; it only emits probabilities.
- Does **not** free ρ per match, fit power/Shin de-vig, or tune the de-vig method (R5/R7 — LOCKED).
- Does **not** use Bayesian/Stan/BivariatePoisson/`HierarchicalBayesianGoalModel` as the baseline.
  These are explicitly **deferred** and only admissible if a later [WP7 backtest](WP7-backtest.md) RPS
  result beats this baseline (see §7).
- Does **not** fetch from the network — all I/O is via [WP1 data](WP1-data.md) loaders / passed-in
  contract objects. Network isolation is a repo invariant ([ADR-0006](../adr/ADR-0006-idempotent-cached-ingest.md)).
- Does **not** run the full tournament Monte Carlo (R32→Final, best-thirds, champion) — that is
  [WP5 tournament](WP5-tournament.md). WP2 owns **group standings only** (the 6-match closed system).
- Does **not** model correct-score markets — The Odds API has **no correct-score market** for
  `soccer_fifa_world_cup` (research §3); scorelines must be modeled from 1X2 + O/U.

---

## 2. Inputs / Outputs

All types are defined in [03-data-contracts](../03-data-contracts.md); reference by name, do not redefine.

### Inputs (contracts consumed)

- `Match` — phase, group, `home`/`away` `TeamRef`, `kickoff_utc`, **`neutral`** flag (host home games
  MEX/CAN/USA are `neutral=False`; everything else `neutral=True`).
- `OddsSnapshot` (with `OddsQuote` list, `MarketKey.H2H_3WAY`/`H2H` + `MarketKey.TOTALS`) — may be
  `None` for marketless matches → triggers the history fallback.
- `FixtureDraw` — to enumerate the 6 matches per group for standings; `groups: dict[str, list[TeamRef]]`.
- Historical results from [WP1 data](WP1-data.md): the `martj42` `results.csv` frame (future fixtures with
  `score = NA` filtered out) for the history-model fit, plus `former_names.csv` for rename reconciliation.
- `Confidence` / `GridSource` / `MarketKey` / `Region` enums.

### Outputs (contracts produced)

- `DevigResult` — intermediate, exposed for audit and for [WP7 backtest](WP7-backtest.md)
  (`vs_market_rps` baseline).
- `ScoreGrid` — **the universal modeling artifact.** One per match. `matrix[h][a] = P(home=h, away=a)`,
  sums to 1; `lambda_home`/`lambda_away`/`rho` populated; `source ∈ {MARKET, HISTORY}`; `provenance`
  lists bookmakers used (market) or the model + fitted-param summary + decay ξ (history).
- **Group standings** — `P(finish kᵗʰ)` per team. **Open contract decision (see §7):** add a small
  `GroupStandingProbs` model to [03-data-contracts](../03-data-contracts.md) rather than inventing a
  parallel type. Candidate shape:

  ```python
  class GroupStandingProbs(BaseModel, frozen=True):
      group: str                                  # "A".."L"
      probs: dict[str, tuple[float, float, float, float]]  # iso3 -> P(1st,2nd,3rd,4th), each row sums to 1
      method: str                                 # "enumerate" | "simulate"
      provenance: list[str] = []
  ```

  These feed [WP5 tournament](WP5-tournament.md) (best-thirds + bracket) and the standings-points
  component of [WP3 scorelines](WP3-scorelines.md)/[WP6 strategy](WP6-strategy.md).

---

## 3. Public interface

`interface.py` — the Protocol (return type `ScoreGrid` is a contract; see
[03-data-contracts §4](../03-data-contracts.md)):

```python
class MatchProbabilityProvider(Protocol):
    def grid(self, match: Match, odds: OddsSnapshot | None) -> ScoreGrid: ...
```

`service.py` — the default implementation that routes market-primary / history-fallback:

```python
class MatchModelService:
    def __init__(self, settings: MatchModelSettings, history: HistoryModel | None = None) -> None: ...
    def grid(self, match: Match, odds: OddsSnapshot | None) -> ScoreGrid: ...   # MarketProbabilityProvider
    def standings(self, group: str, draw: FixtureDraw,
                  grids: Mapping[str, ScoreGrid]) -> GroupStandingProbs: ...
```

Module-level building blocks (concise signatures; all probabilities `float` in [0,1]):

```python
# devig.py
def devig(odds: OddsSnapshot, method: str = "multiplicative") -> DevigResult: ...
    # wraps pb.implied.multiplicative on the 1X2 book and the O/U-2.5 book separately

# invert.py
def invert_to_lambdas(dv: DevigResult, rho: float, max_goals: int = 10,
                      tol: float = 1e-6) -> tuple[float, float]: ...   # -> (lambda_home, lambda_away)
def build_market_grid(match_id: str, lambda_home: float, lambda_away: float,
                      rho: float, max_goals: int = 10) -> ScoreGrid: ...   # source=MARKET, sums to 1

# history.py
class HistoryModel:
    @classmethod
    def fit(cls, results: pd.DataFrame, xi: float = 0.0019,
            as_of: date | None = None) -> "HistoryModel": ...   # DixonColesGoalModel + dixon_coles_weights
    def grid(self, match: Match, max_goals: int = 10) -> ScoreGrid: ...   # source=HISTORY, neutral-aware

# standings.py
def group_standings(group: str, teams: list[TeamRef],
                    grids: Mapping[str, ScoreGrid],
                    tiebreakers: Sequence[Tiebreaker]) -> GroupStandingProbs: ...
```

`config.py` — `pydantic-settings` `MatchModelSettings` (env-overridable; values PROVISIONAL):
`fixed_rho: float = -0.13`, `max_goals: int = 10`, `devig_method: str = "multiplicative"`,
`time_decay_xi: float = 0.0019`, `grid_sum_tol: float = 1e-9`,
`reproduce_tol: float = 1e-3`, `standings_method: str = "enumerate"`,
`history_min_matches: int = 8` (min team history before the fallback is trusted),
`tiebreaker_order: list[str]`.

`errors.py` — exception hierarchy (subclasses of a `MatchModelError`, itself a subclass of the WP0
`ScoritoError`; **no silent failures**):
`DevigError` (odds book missing/degenerate — e.g. no `TOTALS` quote), `InversionError`
(numerical solve failed to converge / produced negative λ), `GridNormalizationError`
(grid does not sum to 1 within tol — raise, do not silently renormalize past tol),
`ReproductionError` (grid does not reproduce input 1X2 / P(over) within `reproduce_tol`),
`HistoryFitError` (penaltyblog fit failed or insufficient history), `StandingsError`.

---

## 4. Key implementation notes

Concrete facts pulled from [01-research-brief](../01-research-brief.md) (§3 stack, §4 methodology);
confidence cited where an objective depends on a disputed value.

### De-vig (`devig.py`)

- `penaltyblog==1.11.0` (prebuilt wheels incl. macOS arm64; Python 3.10–3.14; `import penaltyblog as pb`).
  Use `pb.implied` for de-vig. penaltyblog's own test found **multiplicative most accurate**
  (RPS 0.19724) and method choice **near-negligible** → **LOCKED: multiplicative only** (R5).
- De-vig the **1X2 book** (3 outcomes → normalize to sum 1) and the **O/U-2.5 book** (2 outcomes →
  `p_over_2_5`) **separately** — they are independent two/three-outcome markets, not one joint book.
- Prefer `h2h_3_way` (true 1X2 with draw); if only `h2h` (2-way) is present, that is a degenerate book
  (no draw) → either reconstruct draw from totals/correlation or fall to history. **Open (§7).**
- Bookmaker selection: prefer Pinnacle (sharpest, in EU region per research §3), else median across
  available books; record chosen book(s) in `ScoreGrid.provenance`. **Open (§7).**

### Inversion (`invert.py`) — the core numerical step

- **Identifiability (R7, LOCKED):** 1X2 + O/U 2.5 = **3 constraints** → identifies λ, μ + one shape param
  **only if ρ is fixed**. Free ρ per match is under-determined → overfit. **Fix ρ globally.**
- **Reparametrize** as `supremacy = λ−μ`, `total = λ+μ` for a well-behaved 2-D solve (research §4). The
  three de-vigged probabilities (p_home, p_draw — third is dependent since they sum to 1; plus p_over_2_5)
  give 2 independent equations for the 2 unknowns (sup, tot). Solve with `scipy.optimize` (e.g.
  `brentq`/`fsolve` on residuals against the Dixon-Coles grid marginals) or penaltyblog's
  `pb.models.goal_expectancy` helper if its semantics match (verify at integration — research lists it
  but does not specify the exact signature). Map `(sup,tot) → (λ,μ)`, guard `λ,μ > 0`.
- **Fixed ρ value:** default `−0.13` (research §4 says "~−0.13 from history"; **confidence: medium**,
  the exact value is an estimate). **LOCKED that ρ is fixed; PROVISIONAL on the value** — estimate it
  **once** from a `DixonColesGoalModel` fit on martj42 (read `get_params()['rho']`) and pin it in
  `tournament_2026.yaml`/`MatchModelSettings`. Do **not** re-estimate per match.
- **Dixon-Coles τ correction (1997):** independent Poisson + low-score τ reweighting of
  {0-0, 1-1, 1-0, 0-1} to fix draw underestimation. Apply the same τ(ρ) when building the grid so the
  grid's 1X2 marginals are internally consistent with the ρ used in the solve.
- Build the grid to `max_goals=10` (default), `normalize=True`; the tail beyond 10 is negligible for
  international scorelines. Verify the grid **reproduces** the input de-vigged 1X2 and P(over 2.5) within
  `reproduce_tol` (1e-3) — this is the closed-loop correctness check (acceptance §5) and the reason the
  solve must converge tightly.

### History fallback (`history.py`)

- `DixonColesGoalModel(goals_home, goals_away, teams_home, teams_away, weights=None, neutral_venue=None)`
  — **per-match time-decay weights AND `neutral_venue` are supported at fit time** (research §3, verified
  constructor). `predict(home, away, max_goals=15, normalize=True, neutral_venue=False)` →
  `FootballProbabilityGrid` (`.home_draw_away`, `.total_goals('over', 2.5)`, score matrix, `get_params()`).
- **Time decay:** `pb.dixon_coles_weights` with `φ(t)=exp(−ξt)`, **ξ ≈ 0.0015–0.0023/day** (research §4);
  default `xi=0.0019`. `as_of` controls the decay anchor (= match `kickoff` date for point-in-time fits;
  critical for [WP7 backtest](WP7-backtest.md) walk-forward to avoid look-ahead).
- **Neutral-venue handling (LOCKED policy):** at **fit** time pass martj42's `neutral` column straight
  through (`neutral_venue` per historical match). At **predict** time:
  - host home games (MEX Group A, CAN Group B, USA Group D) → `neutral_venue=False` (home advantage applies);
  - **all other WC2026 group matches → `neutral_venue=True`** (no home advantage). martj42 already encodes
    this on the WC2026 draw rows (research §2, verified) — `Match.neutral` is the single source of truth.
- **Data hygiene:** martj42 `results.csv` future fixtures have `score=NA` → **filter them** before fit.
  Team columns use **current** names (join key = `TeamRef.martj42_name`); the venue `country` column uses
  the **historical** name (do not join on it). Use `former_names.csv` for rename reconciliation.
- **When the fallback fires:** only when `odds is None` or the de-vig book is unusable (missing/degenerate
  market). Most group matches will have market odds (research §3: free tier suffices). If a team has
  `< history_min_matches` usable historical matches, raise `HistoryFitError` rather than emit a
  low-confidence grid silently (no silent failures). **Blend (`GridSource.BLEND`) is out of scope for
  MVP** — defer.

### Group standings (`standings.py`)

- A group is a **closed 6-match system** (4 teams, each plays 3). With each match's `ScoreGrid` giving the
  full scoreline distribution, **exact enumeration is tractable**: per match restrict to a low scoreline
  cap (e.g. 0–6 goals/side captures ≈all mass) and enumerate the joint of 6 matches, accumulating points
  (W=3/D=1/L=0) + goal difference + goals for. Default `standings_method="enumerate"`; provide a
  Monte-Carlo path (`"simulate"`, N≈100k draws sampling each grid) as a fallback if enumeration blows up.
- **WC2026 group tiebreakers (medium confidence — research §2, needs FIFA Regulations PDF):** points →
  goal difference → goals scored → head-to-head (points, then GD, then goals among tied) → fair-play →
  **FIFA ranking (new for 2026)**. The brief flags the exact order (head-to-head-first vs overall-first)
  as **medium confidence**. **Make the tiebreaker order a parameter** (`tiebreaker_order` /
  `Sequence[Tiebreaker]`) so flipping it is config, not code. fair-play and FIFA-ranking tiebreaks are
  effectively deterministic given the same matches → handle ties at those levels by splitting probability
  mass evenly (documented approximation) for the MVP.
- **Why WP2 owns this:** standings are a deterministic function of the 6 group grids only; the
  cross-group best-thirds ranking + bracket slotting are global and belong to
  [WP5 tournament](WP5-tournament.md). Keep the boundary at the group edge.

### General

- `structlog` JSON logging with `match_id` + `trace_id`; log chosen book, source, λ/μ/ρ, and the
  reproduction residual at INFO. Emit `match_model_grids_total{source=...}` if Prometheus is wired.
- Determinism: the same `OddsSnapshot` → byte-identical `ScoreGrid` (required for `entry_hash` /
  reproducibility, contracts §5). Seed any Monte-Carlo standings path from `MatchModelSettings`.

---

## 5. Acceptance criteria (checkable by the overnight loop)

1. **Grid normalizes:** for every produced `ScoreGrid`, `sum(matrix) == 1` within `grid_sum_tol` (1e-9);
   otherwise `GridNormalizationError` is raised (never silently renormalized past tol).
2. **Market reproduction:** for a market grid, `home_draw_away()` reproduces the input `DevigResult`
   `(p_home, p_draw, p_away)` and `p_over(2.5)` reproduces `p_over_2_5`, each within `reproduce_tol`
   (1e-3). This is the closed-loop test of the de-vig→invert→grid pipeline.
3. **Fixed-ρ invariant:** `ScoreGrid.rho` equals the configured `fixed_rho` for **every** market grid
   (no per-match ρ); a test asserts ρ is identical across a batch of distinct matches. The chosen ρ
   value and its provenance are documented in `tournament_2026.yaml` + this spec (R7 documented).
4. **Neutral handling verified:** a host home game (e.g. USA) and a non-host neutral game produce grids
   consistent with `neutral_venue=False` vs `True` respectively (home edge present only for hosts); a unit
   test asserts the host grid's home-win probability exceeds the same fixture modeled neutral, all else equal.
5. **Fallback routing:** `grid(match, odds=None)` returns `source=HISTORY`; `grid(match, odds=<valid>)`
   returns `source=MARKET`; an unusable odds book routes to history (or raises if history is insufficient).
6. **Standings rows valid:** each `GroupStandingProbs.probs[team]` is a length-4 tuple summing to 1
   within tol; the per-position columns also sum to 1 across the 4 teams (each rank assigned exactly once).
7. **No silent failures:** missing required market, non-convergent solve, negative λ, or thin history each
   raise the specific typed exception; nothing returns a degenerate grid silently.
8. **Offline & deterministic:** the full test suite runs with **no network** (recorded fixtures) and is
   reproducible (same input → identical grid). `uv run pytest packages/match_model` passes.

---

## 6. Suggested validation / tests (with recorded fixtures)

Fixtures live under `tests/fixtures/` (recorded API/CSV snapshots, committed) and mirror
[02-repo-skeleton](../02-repo-skeleton.md).

- **`fixtures/odds/`**: a recorded `OddsSnapshot` JSON for a real WC2026 fixture (h2h_3_way + totals,
  Pinnacle/EU) — captured once via [WP1 data](WP1-data.md), then frozen. Also a degenerate snapshot
  (h2h only, no totals) and a missing-totals snapshot for error-path tests.
- **`fixtures/martj42/`**: a trimmed `results.csv` slice (e.g. last ~10 years of a handful of nations +
  the WC2026 draw rows) so the `DixonColesGoalModel` fit runs fast and deterministically; plus a
  `former_names.csv` slice.

Offline test shapes:

- **De-vig unit:** known odds → assert `p_home+p_draw+p_away == 1`, values match a hand-computed
  multiplicative de-vig; compare against `pb.implied` reference output for the same book.
- **Invert round-trip (the headline test):** `devig → invert_to_lambdas → build_market_grid →
  home_draw_away()/p_over(2.5)` recovers the de-vigged inputs within `reproduce_tol`. Parametrize over
  several real fixtures (favorite, even, low-total, high-total) to exercise the solver's range.
- **Fixed-ρ test:** build grids for several distinct fixtures; assert all `ScoreGrid.rho == fixed_rho`.
- **Neutral test:** fit `HistoryModel` on the fixture slice; predict a USA home game with
  `neutral_venue=False` and the same matchup neutral; assert `p_home(non-neutral) > p_home(neutral)`.
- **Standings test:** synthetic group of 4 teams with hand-chosen grids (e.g. one dominant team) →
  assert the dominant team's `P(1st)` is highest and every row/column sums to 1; cross-check
  `enumerate` vs `simulate` agree within MC tolerance on the same grids.
- **Error-path tests:** missing-totals snapshot → `DevigError`; forced non-convergence (degenerate probs)
  → `InversionError`; team with `< history_min_matches` → `HistoryFitError`.
- **Integration smoke (`tests/integration`, marked, opt-in):** verify `penaltyblog==1.11.0` actually
  imports `DixonColesGoalModel` + `pb.implied` + `pb.dixon_coles_weights` in the live env (research §3
  flagged the changelog as stale — verify at integration), kept out of the offline default run.

The de-vigged grids also feed [WP7 backtest](WP7-backtest.md), which scores per-match **RPS** (primary,
ordinal — Constantinou & Fenton) with `vs_market_rps` baseline + a reliability diagram. WP2's own tests
assert correctness (sums/reproduction/neutral); RPS accuracy is judged by WP7 (R6: per-match RPS is
validatable, pool-rank is not).

---

## 7. Key OPEN decisions to research (for the per-package deep-research/brainstorm agent)

- **LOCKED — De-vig method = multiplicative.** No power/Shin tuning (R5). Tradeoff: marginally
  sub-optimal vs power/Shin, but method choice is near-negligible (RPS diff tiny) and the simplicity is
  worth more than the deadline cost. Do not revisit for the deadline.
- **LOCKED — ρ is globally fixed, never freed per match** (R7). Under-identification makes per-match ρ an
  overfit. Tradeoff: a single ρ slightly mis-fits individual games, but the alternative is incoherent.
- **LOCKED — Baseline model = market-inversion (Dixon-Coles grid); history is fallback only**
  ([ADR-0003](../adr/ADR-0003-market-anchored-primary.md)). Bayesian/Stan/BivariatePoisson are deferred
  and only admissible if a [WP7 backtest](WP7-backtest.md) RPS beats this baseline.
- **OPEN — Exact ρ value.** Default −0.13 (research §4, **medium confidence**). Resolve by fitting
  `DixonColesGoalModel` on the full martj42 international set and reading `get_params()['rho']`; consider a
  WC/major-tournament-only subset vs all internationals (tradeoff: more data vs relevance). Pin once.
- **OPEN — Inversion solver mechanics.** Hand-rolled `scipy` residual solve on (sup, tot) vs penaltyblog's
  `goal_expectancy` helper (verify its exact signature/semantics at integration — research lists it but
  not its API). Tradeoff: control/robustness vs less code. Also: bracket/initial-guess strategy for the
  solver and behavior when no `(λ,μ)` reproduces both 1X2 and O/U within tol (a 2-eq/2-unknown system is
  usually solvable, but pathological books exist) — fall to history, widen tol, or raise?
- **OPEN — Bookmaker selection / aggregation.** Pinnacle-only (sharpest, EU region) vs median across books
  vs vig-weighted. Tradeoff: sharpness vs robustness to a single book's outage. Default: prefer Pinnacle,
  fall back to median. Record choice in `provenance`.
- **OPEN — 2-way `h2h` (no draw) handling.** When only `h2h` is present (no `h2h_3_way`), reconstruct the
  draw probability (from totals + supremacy, or a learned draw-rate prior) vs route to history. Tradeoff:
  extra modeling vs losing market info.
- **OPEN — Group tiebreaker order (medium confidence, research §2).** head-to-head-first vs overall-first;
  exact 2026 sequence incl. the **new FIFA-ranking tiebreak**. Resolve from the **FIFA WC2026 Regulations
  PDF**. Parameterized (`tiebreaker_order`) so a flip is config-only; matters for standings but **not** for
  the 72 scoreline picks. Also: how to split probability mass at deterministic tiebreak levels (fair-play /
  FIFA ranking) — even split (default) vs deterministic resolution from data.
- **OPEN — Standings method.** Exact enumeration (with a per-match goal cap) vs Monte Carlo. Tradeoff:
  exactness vs runtime; choose cap so truncated mass < tol. Default enumerate; simulate as escape hatch.
- **OPEN — `GroupStandingProbs` contract addition.** Must be added to
  [03-data-contracts](../03-data-contracts.md) (don't invent a parallel type). See §2 candidate shape;
  confirm field names with [WP5 tournament](WP5-tournament.md) before locking.
- **OPEN — max_goals.** Default 10 (tail negligible for international scorelines). Tradeoff: grid size /
  speed vs tail accuracy; 10 is ample but confirm reproduction tol holds for very-high-total fixtures.

---

## 8. MVP vs upside split

### MVP — must ship for the 2026-06-11 21:00 CET group deadline

- `devig.py` (multiplicative, 1X2 + O/U 2.5) → `DevigResult`.
- `invert.py`: sup/tot reparametrized solve, **fixed ρ**, build `ScoreGrid` (`source=MARKET`) that
  reproduces inputs within tol.
- `MatchProbabilityProvider` Protocol + `MatchModelService` returning market grids for all group matches
  that have odds.
- `history.py` fallback (Dixon-Coles + time-decay + neutral handling) for the **marketless/illiquid**
  subset only.
- `standings.py` group-standings probabilities with parameterized tiebreakers (enumerate path).
- Offline deterministic test suite covering acceptance criteria §5; `errors.py` with no-silent-failure
  paths.

### Upside / later (post-deadline; gate on [WP7 backtest](WP7-backtest.md))

- `GridSource.BLEND` (market × history shrinkage for thin/illiquid markets).
- Re-estimating / tournament-specific ρ; per-confederation or per-tier ρ if a backtest justifies it.
- Alternative models (BivariatePoisson / Bayesian / Weibull-copula) **only if** they beat the baseline RPS
  in WP7 — explicitly deferred (R2: market is the single source of truth, no edge claim required).
- Monte-Carlo standings path tuning + propagating market-implied uncertainty into the standings
  distribution (parametric bootstrap is only coherent for the trained branch — for the market core, sample
  market-implied uncertainty; research §4). Hands the knockout/champion sim to [WP5](WP5-tournament.md).
- Late-refresh support: re-deriving grids from a fresh `OddsSnapshot` near kickoff for the per-round
  knockout entries (deferring KO picks is a structural edge — research §5).
