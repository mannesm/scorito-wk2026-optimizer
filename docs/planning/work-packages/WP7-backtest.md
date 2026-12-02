# WP7 — Backtest (`scorito_backtest`)

**Tier:** validation · **Deadline relevance:** Mostly post-deadline correctness work, BUT the `scorito backtest` gate scaffold (deterministic pass/fail) is needed by the overnight loop's Stop hook from day one — so a *thin gate that runs and returns a verdict* must land before 2026-06-11 even if the metric thresholds are still loose. · **Depends on:** [WP0 contracts](WP0-contracts.md), [WP1 data](WP1-data.md), [WP2 match_model](WP2-match_model.md). Optionally consumes [WP3 scorelines](WP3-scorelines.md), [WP4 topscorers](WP4-topscorers.md), [WP6 strategy](WP6-strategy.md) for full-Entry rule scoring (degrades gracefully if absent).

> Status: **PROVISIONAL**. Locked vs open is marked per item. This is the correctness anchor: it tells the rest of the project whether anything actually works out-of-sample. Its hardest job is **refusing to lie** — it must not claim an edge it cannot measure, and must not let temporal leakage manufacture a fake edge. See risk-register R2 (no edge claim), R6 (1 tournament = 1 sample), R7 (fix ρ globally). Cross-refs: [01-research-brief §4 Methodology](../01-research-brief.md), [03-data-contracts §6 Validation](../03-data-contracts.md), [02-repo-skeleton](../02-repo-skeleton.md).

---

## 1. Scope — does / does NOT

**DOES**

- Run a **point-in-time WALK-FORWARD backtest**: for each prediction date `D`, train/calibrate the model strictly on matches with `date < D`, then predict matches on `D`. No future data, ever (LOCKED principle).
- Evaluate over **WC2022, Euro2020, Euro2024** (all present in `martj42/international_results`; `openfootball/euro` as a CC0 cross-check supplement only — not a separate code path unless martj42 coverage gaps are found).
- Compute metrics via **`pb.metrics`**: **RPS as the PRIMARY headline** (ordinal, Constantinou & Fenton 2012), **Brier + log-loss as secondary**. Accuracy is explicitly NOT a headline.
- Produce a **REQUIRED reliability / calibration diagram** (binned predicted-vs-observed) — both as the `reliability_bins` data on [`CalibrationReport`](../03-data-contracts.md) and as a rendered PNG/SVG artifact.
- Compute the **market baseline**: de-vigged pre-kickoff (closing-ish) odds RPS → `vs_market_rps`, so we can answer the only honest question: *does any history-trained model beat the market out-of-sample?* (Expectation per [R2](../01-research-brief.md): it usually does not — that is a valid, reportable result.)
- Score a **full simulated [`Entry`](../03-data-contracts.md)** against the **ACTUAL Scorito rules** on a past tournament → [`RuleScoringResult`](../03-data-contracts.md), broken down per component (scorelines / standings / topscorers / champion). This validates that the scoring/EV machinery is internally consistent end-to-end — NOT that the pool-rank strategy wins.
- Expose a **single deterministic CLI gate** (`scorito backtest`) with explicit pass/fail thresholds for the overnight loop's Stop hook.
- Guard against **Elo-as-feature leakage** (see §4): Elo ratings are themselves trained on match history; if used as a feature they must be the *as-of-date* rating, not a rating computed with future results.

**Does NOT**

- Does NOT claim the **pool-RANK / P(win) strategy** is validated. With 3 tournaments, **N=1 sample for any tournament-level claim** ([R6](../01-research-brief.md), LOCKED). We validate **per-match RPS** (decent N: ~150+ matches) and **score-grid calibration** only. The CLI must emit a loud disclaimer banner on the rule-scoring section.
- Does NOT hit the network during a backtest run. It uses **recorded fixtures** (parquet snapshots from [WP1](WP1-data.md)) only. The Odds API **historical endpoint is 10× cost** ([research §3](../01-research-brief.md)) — we never call it in CI; market-baseline odds for past tournaments come from a one-time recorded snapshot (football-data.co.uk via `pb.scrapers.FootballData`, or a committed fixture).
- Does NOT do hyperparameter tuning / model selection inside the gate (that would itself leak across the walk-forward folds and inflate scores). Tuning, if any, is a separate offline notebook with its own held-out split.
- Does NOT own the model — it depends on [WP2](WP2-match_model.md)'s `MatchProbabilityProvider`. It is a *consumer/judge*, not a modeler.
- Does NOT compute its own RPS/Brier formulas — it delegates to `pb.metrics` (single source of truth), only falling back to a tiny vendored implementation if a `pb.metrics` signature mismatch is found at integration.

---

## 2. Inputs / Outputs (contract types)

**Inputs (consumed)** — all from [03-data-contracts](../03-data-contracts.md):

- [`Match`](../03-data-contracts.md) / [`FixtureDraw`](../03-data-contracts.md) — the fixtures to predict (with `kickoff_utc`, `neutral`).
- Actual results — martj42 `results.csv` rows (`home_score`/`away_score`) joined to `Match` via [`TeamRef`](../03-data-contracts.md) crosswalk. **Filter `NA` score rows** (future fixtures) — LOCKED.
- [`ScoreGrid`](../03-data-contracts.md) — produced by [WP2](WP2-match_model.md)'s `MatchProbabilityProvider.grid(match, odds)`; the thing under test. Carries `source: GridSource` (`MARKET` / `HISTORY` / `BLEND`).
- [`OddsSnapshot`](../03-data-contracts.md) / [`DevigResult`](../03-data-contracts.md) — recorded pre-kickoff odds for the market baseline.
- [`ScoringRules`](../03-data-contracts.md) + [`Entry`](../03-data-contracts.md) (with `ScorelinePick` / `TopscorerPick` / `ChampionPick`) — for the rule-scoring leg.

**Outputs (produced)** — extend [03-data-contracts §6](../03-data-contracts.md) (these already exist there; this WP is their primary producer):

- [`CalibrationReport`](../03-data-contracts.md) per dataset (`rps`, `brier`, `log_loss`, `reliability_bins`, `vs_market_rps`).
- [`RuleScoringResult`](../03-data-contracts.md) per dataset (`total_points`, `per_component`).
- **NEW contract additions requested** (see §7 / structured summary): `BacktestVerdict` (the gate result: pass/fail + per-threshold breakdown), and an optional `WalkForwardFold` record for auditability. Proposed shapes in §3 — to be confirmed with the WP0 owner, NOT silently diverged.

---

## 3. Public interface

Lives in `packages/backtest/src/scorito_backtest/` with the house layout (`__init__/interface/config/service/types/schemas/errors/dependencies`). `interface.py` defines Protocols; `service.py` implements; the CLI command is registered by [WP8 orchestration](WP8-orchestration.md) but the gate function lives here so it is unit-testable.

```python
# interface.py  — concise, PROVISIONAL signatures
from typing import Protocol, Sequence

class WalkForwardSplitter(Protocol):
    """Yields point-in-time folds: train strictly before each test date."""
    def folds(self, matches: Sequence[Match]) -> Iterator["WalkForwardFold"]: ...
    # invariant (asserted, not just documented): max(train.date) < min(test.date)

class Backtester(Protocol):
    def evaluate(
        self,
        dataset: str,                       # "WC2022" | "EURO2020" | "EURO2024"
        provider: MatchProbabilityProvider, # from WP2 — the model under test
        rules: ScoringRules,
    ) -> CalibrationReport: ...

class RuleScorer(Protocol):
    """Score a fully-built Entry against ACTUAL Scorito rules on a past event."""
    def score(self, entry: Entry, results: ResultSet, rules: ScoringRules) -> RuleScoringResult: ...

# service.py — the gate the overnight loop calls
def run_gate(config: BacktestConfig) -> "BacktestVerdict": ...
    # deterministic: same fixtures + same code + same thresholds -> same verdict
```

```python
# types.py — PROPOSED new contracts (confirm with WP0 owner; do not silently diverge)
class WalkForwardFold(BaseModel, frozen=True):
    test_date: date
    n_train: int
    n_test: int
    train_max_date: date          # asserted < test_date  (leakage tripwire, persisted for audit)

class ThresholdCheck(BaseModel, frozen=True):
    name: str                     # "rps_max", "calibration_ece_max", "beats_market", "leakage_free"
    observed: float | bool
    threshold: float | bool
    passed: bool

class BacktestVerdict(BaseModel, frozen=True):
    passed: bool                  # AND over all required checks
    checks: list[ThresholdCheck]
    reports: list[CalibrationReport]
    rule_scoring: list[RuleScoringResult]
    reliability_diagram_paths: list[str]   # rendered artifacts
    generated_utc: datetime
    fixtures_digest: str          # hash of input fixtures → determinism proof
```

**RPS computation note:** use `pb.metrics` RPS over the **ordinal 1X2 outcome** (Home/Draw/Away is ordinal: Constantinou & Fenton). RPS per match `= 1/(r-1) · Σ_{i=1}^{r-1} (Σ_{j≤i} (p_j − o_j))²` with `r=3`. The model's 1X2 vector comes from `ScoreGrid.home_draw_away()`; the observed `o` is a one-hot of the actual result. The market baseline uses `DevigResult` (p_home/p_draw/p_away). Report the **paired difference** `rps_model − vs_market_rps` (negative = model better) — this is the only edge claim allowed, and it must be reported as a distribution/CI over matches, not a single number.

---

## 4. Key implementation notes

**Temporal leakage — the central correctness property (LOCKED principle from [research §4](../01-research-brief.md)):**

- Walk-forward, not k-fold. For each test date `D`, the training set is `{m : m.date < D}` (strict `<`, not `≤` — a same-day earlier match must not train a same-day later one unless kickoff ordering is enforced; default to date-granularity strict `<` and document the conservatism).
- **Assert it in code**, every fold: `assert fold.train_max_date < fold.test_date` raises `TemporalLeakageError` (custom, in `errors.py`). This assertion is itself a gate check (`leakage_free`).
- **Time-decay weights** must be computed relative to `D` only: `φ(t) = exp(-ξ·(D − t))`, `ξ ≈ 0.0015–0.0023/day` ([research §4](../01-research-brief.md), medium confidence — cite when a result depends on the exact ξ). Never pass a weight that references a date ≥ D.
- **neutral_venue** flag: WC2022/Euro finals are largely neutral; martj42 `neutral` flags encode host exceptions ([research §2](../01-research-brief.md), verified). Pass through to `DixonColesGoalModel(..., neutral_venue=...)` so the home-advantage γ is not falsely applied.

**Elo-as-feature is leak-prone — GUARD IT (explicit task requirement):**

- The Kaggle Elo dataset is *itself* trained on match results and **ends 2025-12-13** ([research §3](../01-research-brief.md)). For a backtest at date `D`, the only non-leaking Elo is the **rating as-of the day before D** (`date < D`). Using the published end-of-dataset rating for a 2022 match is forward-leakage.
- Default policy (PROVISIONAL): **do NOT use Elo as a feature in the backtested model** unless WP2 explicitly recomputes Elo walk-forward via `pb.ratings.Elo` fed only `date < D` matches. If Elo *is* used, the splitter must own Elo recomputation per fold and assert no future match contributed. Mark any Elo-using config with a `leakage_audited: true` flag or the gate refuses to score it.

**Market baseline (the `R2` honesty check, LOCKED):**

- Baseline = **de-vigged pre-kickoff odds**, multiplicative de-vig via `pb.implied` ([research §4](../01-research-brief.md): multiplicative empirically ~best, diff negligible — do not tune).
- Source for past odds: **`pb.scrapers.FootballData`** (football-data.co.uk has historical 1X2 closing odds for major tournaments) recorded ONCE to a fixture. **Do NOT use The Odds API historical endpoint** (10× credits — [research §3](../01-research-brief.md) budget trap). If football-data coverage of international tournaments is thin, the market baseline degrades to "available matches only" and reports `n` honestly rather than fabricating.
- "Beating the market" is a high bar and the expected outcome is that the history model does NOT beat it ([R2](../01-research-brief.md)). The gate's `beats_market` check is therefore **informational / non-blocking by default** — failing it is a finding, not a build break. (OPEN: whether to make it blocking once the market-anchored core is the primary; see §7.)

**Rule scoring leg (the end-to-end EV machinery check):**

- Build an `Entry` for a *past* tournament using the same scoreline/topscorer/champion machinery ([WP3](WP3-scorelines.md)/[WP4](WP4-topscorers.md)/[WP6](WP6-strategy.md)), score it with the **actual** `ScoringRules` for that edition, and compare to a couple of naive baselines (all-1-0, modal-scoreline, chalk-champion) to confirm the optimizer is not *worse* than trivial heuristics.
- **`ScoringRules` for past editions differ** from WK2026 and are themselves only partially known ([research §1](../01-research-brief.md): EK2024 group match = 90/60). Ship `config/scoring_rules.euro2024.yaml` etc. with `Confidence` flags; the rule-scoring leg is illustrative unless those are `verified`. The leg's job is **machinery validation** (does the pipeline produce a coherent score), not strategy validation.
- **Penalty shootouts do NOT count**; knockout results are **120 minutes incl. ET** ([research §1](../01-research-brief.md), medium). When scoring KO matches from martj42, use `results.csv` score (which is the 120-min score) and ignore `shootouts.csv` for points. Document this.

**`pb` integration gotchas ([research §3](../01-research-brief.md)):** `import penaltyblog as pb`; verify `pb.metrics` RPS signature at integration (vendored fallback ready). `pb.backtest` exists but **do not delegate the temporal/leakage logic to it** — we own the point-in-time guarantee explicitly so it is auditable. `FootballProbabilityGrid.home_draw_away` gives the 1X2 vector; the `ScoreGrid` contract already exposes `home_draw_away()`.

**Determinism:** seed any RNG (`numpy` default_rng with a config seed); sort fixtures canonically; hash the fixture set into `fixtures_digest`. Same inputs → same `BacktestVerdict`. No wall-clock-dependent behavior except the `generated_utc` stamp (excluded from the digest).

---

## 5. Acceptance criteria (checkable by the overnight loop)

1. **No temporal leakage:** for every fold, `train_max_date < test_date` is asserted; a deliberately-corrupted fixture (a future match in the train set) makes `run_gate` raise `TemporalLeakageError` / fail the `leakage_free` check. (Test exists and is red on the corrupt fixture, green otherwise.)
2. **Reliability diagram produced:** `BacktestVerdict.reliability_diagram_paths` is non-empty and the files exist on disk after a run; `CalibrationReport.reliability_bins` is populated (≥5 bins, each `(predicted, observed, n)`).
3. **vs-market comparison reported:** `CalibrationReport.vs_market_rps` is set whenever baseline odds fixtures exist; the paired `rps_model − vs_market_rps` is printed with `n` and a CI/spread. If baseline odds are missing, it is `None` and the CLI says so explicitly (no silent zero).
4. **Deterministic pass/fail gate:** `scorito backtest` exits `0` on pass, non-zero on fail; running it twice on the same fixtures yields the identical `BacktestVerdict` (same `fixtures_digest`, same `checks`). Exit code is consumable by the Stop hook.
5. **RPS is the headline:** the CLI summary leads with per-dataset RPS (PRIMARY), then Brier/log-loss (secondary); accuracy is absent from the headline.
6. **Rule scoring runs end-to-end** and emits `RuleScoringResult` with `per_component` summing to `total_points`, AND prints the **N=1 disclaimer banner** ([R6](../01-research-brief.md)) that pool-rank is NOT validated.
7. **Offline:** the entire gate runs with the network disabled (CI sets `NO_NETWORK=1` / firewall denies egress) using only committed fixtures.
8. **No silent failures:** missing fixtures / unresolvable teams / empty datasets raise typed errors from `errors.py`, never produce a misleadingly-passing verdict.

**Thresholds (PROVISIONAL — loose at first, tightened post-deadline):**

- `rps_max`: sanity ceiling (e.g. RPS ≤ 0.25 on each dataset; literature good models land ~0.19–0.21, market ~0.197 per [research §3](../01-research-brief.md)). Start permissive to avoid blocking the loop, tighten as the model matures.
- `calibration_ece_max`: expected calibration error ceiling (e.g. ≤ 0.10). PROVISIONAL.
- `leakage_free`: must be `True` (BLOCKING, always).
- `beats_market`: informational/non-blocking by default (see §4 / §7).

---

## 6. Suggested validation / tests (with recorded fixtures)

Fixtures live under `tests/fixtures/backtest/` (parquet/CSV snapshots — committed, small):

- `martj42_results_subset.parquet` — WC2022 + Euro2020 + Euro2024 result rows (a few hundred), incl. a couple of `NA`-score future rows to prove the filter works.
- `footballdata_odds_subset.parquet` — recorded historical 1X2 odds for a subset of those matches (market baseline).
- `score_grids_wc2022.parquet` — pre-computed `ScoreGrid`s from a frozen WP2 provider, so backtest tests don't need to fit models (fast, deterministic). A `FakeMatchProbabilityProvider` reads these.
- `entry_wc2022_sample.json` — a serialized `Entry` for the rule-scoring leg.
- `scoring_rules.wc2022.yaml` / `.euro2024.yaml` — past-edition rule configs.

Offline test shape:

- `test_walk_forward_no_leakage`: feed the splitter the subset; assert every `WalkForwardFold.train_max_date < test_date`; then inject a future-dated training match and assert `TemporalLeakageError`.
- `test_na_rows_filtered`: assert future `NA`-score rows never enter train or test.
- `test_rps_matches_pb`: tiny hand-computed 3-outcome example; assert our RPS == `pb.metrics` RPS == the closed-form value (pins the `pb` integration).
- `test_reliability_bins_populated` + `test_diagram_file_written`: run the `FakeMatchProbabilityProvider`, assert bins and a PNG/SVG on disk.
- `test_vs_market_reported` and `test_vs_market_none_when_missing`: with and without the odds fixture.
- `test_gate_deterministic`: run `run_gate` twice, assert identical `BacktestVerdict` (ignoring `generated_utc`); assert same `fixtures_digest`.
- `test_gate_exit_codes`: pass-config → exit 0; a config with a deliberately tiny `rps_max` → exit non-zero (proves the loop can be blocked).
- `test_rule_scoring_components_sum` + `test_disclaimer_printed`: `per_component` sums to `total_points`; the N=1 banner is in stdout.
- `test_elo_feature_rejected_without_audit`: a provider config using Elo without `leakage_audited` is refused.

`pytest` + `pytest-asyncio`; mark slow/model-fitting tests `@pytest.mark.slow` and exclude from the gate's fast path.

---

## 7. Key OPEN decisions to research

- **[LOCKED] Walk-forward, not k-fold; strict `date < D`; assert per fold.** ([research §4](../01-research-brief.md))
- **[LOCKED] RPS primary (ordinal), Brier/log-loss secondary, reliability diagram required, accuracy not a headline.** ([research §4](../01-research-brief.md))
- **[LOCKED] Market baseline = multiplicative de-vigged odds; do NOT use The Odds API historical endpoint.** ([research §3/§4](../01-research-brief.md))
- **[LOCKED] N=1 for tournament-level claims — validate per-match RPS + calibration only, never pool-rank.** ([R6](../01-research-brief.md))
- **[LOCKED] Fix ρ globally; never free per-match in the backtested model.** ([R7](../01-research-brief.md))
- **[OPEN] Is `beats_market` a blocking gate check?** Tradeoff: blocking enforces honesty (don't ship a model worse than the market) but the **market-anchored core IS the market**, so for the primary path "beating the market" is ill-posed; for the history *fallback*, expecting it to beat the market is unrealistic ([R2](../01-research-brief.md)). Provisional: informational-only; revisit once WP2's primary/fallback split is concrete.
- **[OPEN] Exact RPS thresholds (`rps_max`, `calibration_ece_max`).** Tradeoff: too tight blocks the overnight loop on a half-built model (and the loop only tolerates 8 consecutive Stop-hook blocks before override — [research §6](../01-research-brief.md)); too loose makes the gate meaningless. Provisional: start permissive (RPS ≤ 0.25), ratchet down in a follow-up once a real model exists. Per-package deep-research agent should pull published WC/Euro RPS benchmarks to set defensible numbers.
- **[OPEN] Train-set scope per fold: international-only vs all-football, and time-decay ξ.** Tradeoff: international-only matches the target distribution but is data-thin early in history; including club/friendly inflates N but dilutes. ξ controls recency weight (0.0015–0.0023/day, [research §4](../01-research-brief.md), medium confidence) — the chosen ξ measurably moves RPS, so cite confidence wherever a pass/fail depends on it. Coordinate with [WP2](WP2-match_model.md) — the backtest must use the *same* training policy WP2 uses in production, or it validates the wrong thing.
- **[OPEN] Should Elo ever be a feature?** Provisional: NO by default (leak-prone, dataset ends 2025-12-13 — [research §3](../01-research-brief.md)). If yes, splitter owns walk-forward Elo recomputation and the `leakage_audited` flag is mandatory. Per-package agent to decide whether the complexity is worth any RPS gain.
- **[OPEN] Reliability diagram: 1X2-per-outcome vs a single "favorite" calibration curve, and bin count/strategy (equal-width vs equal-frequency).** Tradeoff: per-outcome is more informative but 3× the plots; equal-frequency bins are more honest with sparse data. Provisional: equal-frequency, 10 bins, one curve per outcome.
- **[OPEN] `openfootball/euro` actually needed?** martj42 already contains Euro2020/2024 ([research §3](../01-research-brief.md)). Provisional: martj42 only; bring in openfootball only if a goalscorer-level gap blocks the topscorer rule-scoring leg.
- **[OPEN] New contracts `BacktestVerdict` / `WalkForwardFold` / `ThresholdCheck` — confirm shape with [WP0](WP0-contracts.md) owner** (they live in `scorito_backtest.types` unless WP0 wants them shared). Tradeoff: keeping them local to WP7 avoids bloating `contracts`; promoting them to `contracts` lets WP8 type the CLI output without importing `backtest`.

---

## 8. MVP vs upside split

**Minimum that ships by 2026-06-11 (the gate scaffold the loop needs):**

- `scorito backtest` CLI command that **runs offline on committed fixtures and returns a deterministic exit code** consumable by the Stop hook.
- The **`leakage_free` assertion** wired and tested (the one BLOCKING check) — even before any threshold is meaningful, the loop must never be able to ship a leaky model.
- **RPS (via `pb.metrics`) + reliability bins** computed on at least ONE dataset (WC2022) with `FakeMatchProbabilityProvider` fixtures, plus a rendered reliability diagram.
- `BacktestVerdict` returned with permissive provisional thresholds (loop is not falsely blocked).
- Disclaimer banner present so no one mistakes the scaffold for validation.

> Rationale: this WP is `validation` tier (mostly post-deadline), but the **gate is infrastructure** — [02-repo-skeleton](../02-repo-skeleton.md) and [research §6](../01-research-brief.md) put the Stop-hook backtest gate on the critical path for the overnight loop's self-closing behavior. Ship a thin, honest gate now; deepen the metrics later.

**Upside / later (post-deadline):**

- Full walk-forward over all three tournaments with the **real WP2 provider** (not just fixtures), market baseline from recorded football-data odds, and the `beats_market` finding reported.
- Tightened, benchmark-justified RPS/ECE thresholds; ratchet logic.
- Full **`RuleScoringResult`** end-to-end with real past-edition `ScoringRules` and naive-baseline comparisons (all-1-0 / modal / chalk).
- Walk-forward Elo recomputation path (if research decides Elo earns its place).
- Per-outcome reliability curves, equal-frequency binning, and paired-RPS confidence intervals.
- `openfootball/euro` cross-check ingestion if a goalscorer gap appears.
