# WP3 — Scorelines (`scorito_scorelines`)

**Tier:** mvp · **Deadline relevance:** Produces the 72 group scoreline picks that are the bulk of the **2026-06-11 21:00 CET** group submission; on the critical path. · **Depends on:** [WP0 contracts](../03-data-contracts.md), [WP2 match_model](../02-repo-skeleton.md) (consumes `ScoreGrid`). Soft dependency on [WP5 tournament](../02-repo-skeleton.md) only if standings-coupling reuses its MC; the MVP does its own lightweight standings math.

> Status: **PROVISIONAL**. Every technical choice here is overridable by the per-package implementation/research agent. Locked items are flagged `LOCKED`; everything else is `OPEN` with tradeoffs. Conventions per [00-decision-log](../00-decision-log.md): `uv` + Python 3.13, package layout `__init__/interface/config/service/types/schemas/errors/dependencies`, `pydantic-settings`, `structlog`, `pytest` + `pytest-asyncio`, custom exception hierarchy, no silent failures.

---

## 1. Scope — does / does NOT

**DOES**

- For each of the 72 group matches, pick the single `(home_goals, away_goals)` scoreline that **maximizes expected Scorito points** under the active [`ScoringRules`](../03-data-contracts.md#2-the-objective-scoringrules-scoringpy).
- Compute **true E[points]** by summing `P(h,a) * points(pick | h,a)` over the full [`ScoreGrid`](../03-data-contracts.md#4-odds--match-probabilities-schemaspy) — NOT by returning the modal cell (the mode is non-elicitable; see §4).
- Be **rule-agnostic**: the EV calculation is parameterized over (a) does exact-credit *stack* additively with toto, (b) whether a partial-credit *closeness* tier exists, (c) per-phase exact/toto values, (d) optional goal-difference bonus. Whichever disputed scheme [01-research-brief §1](../01-research-brief.md) confirms, the argmax recomputes with **no code change** (risk R1).
- Handle the **inter-match coupling** through the implied final group table (group-standings points): a per-match scoreline pick also moves the probability of getting *standings* points right. Provide at least a naive (independent) optimizer and a coupling-aware optimizer (see §3, §7) and pick the higher total-EV result.
- Emit a [`ScorelinePick`](../03-data-contracts.md#5-the-entry-schemaspy--the-deliverable) per match including `expected_points`, `grid_source`, and `top_alternatives` (for WP6's sanity panel).
- Surface a **per-group standings sub-report** (chosen scorelines → implied table → E[standings points]) so the coupling gain is auditable.

**Does NOT**

- Build score grids or de-vig odds (that is [WP2 match_model](../02-repo-skeleton.md); WP3 consumes `ScoreGrid` only).
- Pick topscorers ([WP4](../02-repo-skeleton.md)) or the champion / knockout entries (WP5/WP6).
- Decide the *objective* (E[points] vs P(win) vs expected-rank) — that is [WP6 strategy](../02-repo-skeleton.md). WP3 maximizes **E[Scorito points]**; WP6 may later re-rank candidate scorelines under a field/contrarian objective using the same per-cell EV machinery. WP3 must expose enough (top_alternatives + per-cell EV) to make that possible without re-running.
- Read the network, parse APIs, or write the final fill-sheet ([WP1](../02-repo-skeleton.md)/[WP6](../02-repo-skeleton.md)).
- Verify the scoring numbers — it trusts `ScoringRules` and refuses to run on `PROVISIONAL` fields per the WP0 gate (see §4).

---

## 2. Inputs / Outputs

**Inputs (contract types consumed)** — all from [03-data-contracts](../03-data-contracts.md):

- [`ScoreGrid`](../03-data-contracts.md#4-odds--match-probabilities-schemaspy) — one per match (from WP2). `matrix[h][a] = P(home=h, away=a)`, sums to 1; carries `max_goals`, `source` (`GridSource`), `provenance`. Derived helpers `p_exact(h,a)`, `p_result()`, `home_draw_away()` are used heavily.
- [`Match`](../03-data-contracts.md#3-teams-fixtures-players-schemaspy--crosswalkpy) — for `match_id`, `group`, `home`/`away` `TeamRef`, `phase` (always `GROUP` here).
- [`FixtureDraw`](../03-data-contracts.md#3-teams-fixtures-players-schemaspy--crosswalkpy) — needed for the **standings coupling**: which 6 matches belong to each group, and the 4 `TeamRef`s per group.
- [`ScoringRules`](../03-data-contracts.md#2-the-objective-scoringrules-scoringpy) — the objective. Reads `match[Phase.GROUP].exact/.toto`, `exact_and_toto_stack`, `closeness_tier`, `goal_difference_bonus`, `standings_per_position`.
- `enums`: [`Phase`](../03-data-contracts.md#1-enums-enumspy) (`GROUP`), `GridSource`.

**Outputs (contract types produced)**:

- `list[ScorelinePick]` (72 for the group phase) — the deliverable WP6 assembles into [`Entry.scorelines`](../03-data-contracts.md#5-the-entry-schemaspy--the-deliverable).
- A package-local `GroupStandingsReport` (in `types.py`, NOT a contract — keep it WP3-internal unless WP5/WP6 ask for it via an "Open contract decisions" note) summarizing implied table probabilities and E[standings points] per group, plus `naive_total_ev` vs `coupled_total_ev` for the acceptance test.

No new contract types are *required*. One **possible** contract addition is flagged in §7 (a per-cell EV breakdown on `ScorelinePick`) — only add it if WP6 needs it.

---

## 3. Public interface

`interface.py` (Protocols, referencing contracts; concise signatures — illustrative, not final):

```python
# scorito_scorelines/interface.py
from typing import Protocol
from scorito_contracts.schemas import ScoreGrid, ScorelinePick, FixtureDraw, Match
from scorito_contracts.scoring import ScoringRules

class PointsFunction(Protocol):
    """Rule-agnostic E[points] kernel for ONE match's scoreline pick."""
    def points(self, pick: tuple[int, int], actual: tuple[int, int]) -> float:
        """Scorito points awarded for `pick` given the true result `actual`,
        under the bound ScoringRules (stack/closeness/gd handled internally)."""

    def expected_points(self, pick: tuple[int, int], grid: ScoreGrid) -> float:
        """sum over (h,a) of grid.p_exact(h,a) * self.points(pick, (h,a))."""

class ScorelineOptimizer(Protocol):
    def pick_match(self, grid: ScoreGrid) -> ScorelinePick:
        """Stage-1 independent per-match argmax of expected_points; fills top_alternatives."""

    def pick_group_stage(
        self,
        grids: dict[str, ScoreGrid],     # match_id -> grid
        draw: FixtureDraw,
        rules: ScoringRules,
    ) -> list[ScorelinePick]:
        """All 72 picks. Coupling-aware: may trade a little match-EV for standings-EV
        so the GROUP TOTAL E[points] (match + standings) is maximized."""
```

`service.py` — `ScorelineService` (the concrete implementation):

- `make_points_function(rules: ScoringRules) -> PointsFunction` — builds the kernel from the active rules; calls `rules.assert_verified(used=...)` first.
- `ev_surface(grid, pts) -> dict[tuple[int,int], float]` — full per-cell EV map (the basis for `top_alternatives` and for WP6 re-ranking).
- `standings_ev(picks_for_group, group_teams, rules) -> float` and the local-search coupler (see §4).

`config.py` — `ScorelinesSettings(BaseSettings)`: `coupling_mode: Literal["off","local_search","joint"] = "local_search"`, `top_alternatives_k: int = 3`, `local_search_iters: int = 200`, `standings_samples: int = 0` (0 = exact enumeration; >0 = MC), `points_clamp_max_goals: int | None = None`.

`errors.py` — extend the shared hierarchy: `ScorelinesError(ScoritoError)`, `ProvisionalRulesError(ScorelinesError)` (raised when a used rule is `PROVISIONAL` and strict), `DegenerateGridError` (grid does not sum to ~1, or all-zero), `IncompleteFixtureError` (a group lacks its 6 matches).

---

## 4. Key implementation notes

Concrete facts and gotchas pulled from [01-research-brief](../01-research-brief.md); confidence cited where the objective depends on a disputed value.

**A. The mode is NOT the EV-maximizer — this is the central correctness fact.**

- The modal scoreline is **non-elicitable** (Gneiting 2011; Heinrich 2014, cited in [brief §4](../01-research-brief.md)) ⇒ returning `argmax_{h,a} matrix[h][a]` is **wrong**. We must compute true `E[points]` per candidate pick and argmax over *that*.
- Empirically expect (brief §4): **bias toward low decisive scores (1-0)** over inflated ones (3-0), and **avoid over-picking draws** (~20% base rate; the mode often lands on 1-1, which is rarely the EV pick once exact-credit is shared across many likely scorelines). This is a built-in **sanity check** for §6.
- Concretely: `E[points](pick) = exact_credit * P(exact==pick) + toto_credit * P(same 1X2 as pick) [+ closeness/gd terms]`, where the toto term is `P(result(pick))` from `grid.p_result()`. With **no stacking** (default, see B), points for a pick that is both exactly right and toto-right is `max(exact, toto)` per result, so the per-cell formula must avoid double counting.

**B. Rule-agnostic E[points] kernel (the R1 mitigation).** The `points(pick, actual)` function is built once from `ScoringRules` and must handle all disputed schemes by reading config, never literals:

- `exact_match`: `pick == actual` → award `exact`.
- `toto_match`: `sign(pick_home - pick_away) == sign(actual_home - actual_away)` → award `toto`.
- `exact_and_toto_stack` ([contract RuleValue](../03-data-contracts.md#2-the-objective-scoringrules-scoringpy)): `1.0` ⇒ additive (`exact + toto` when both hit); `0.0` ⇒ `max(exact, toto)` (default; "max (no stack)" inferred medium-confidence in [brief §1 DISPUTED](../01-research-brief.md)). **This flag is DISPUTED** — do not hardcode; the kernel branches on it.
- `closeness_tier` (optional, DISPUTED — "one source implied a 1/1.5/3 closeness scheme nobody else corroborates"): if present, a partial-credit band (e.g. correct result + goal-difference, or correct result within ±1 total goal) earns an intermediate value. Implement as a generic `tier(pick, actual) -> level` mapped to config values; **OPEN exactly which closeness predicate** (see §7).
- `goal_difference_bonus` (optional): award if `pick_home - pick_away == actual_home - actual_away`.
- Phase is always `Phase.GROUP` here, but read `rules.match[phase]` so the same kernel serves WP6/knockout reuse.
- **Robustness note from [brief §1](../01-research-brief.md):** the exact:toto *ratio* (~1.5:1) is stable across candidate schemes (45/30 vs 90/60), so **relative scoreline rankings are robust** even under the wrong absolute scale. The *closeness* and *stack* flags are the parts that can actually flip a pick, so test both settings explicitly.

**C. The provisional-rules gate (no silent failures).** Before optimizing, call `rules.assert_verified(used={...})` ([contract](../03-data-contracts.md#2-the-objective-scoringrules-scoringpy)) with the exact set of fields WP3 reads. In `strict` mode raise `ProvisionalRulesError`; otherwise emit a loud `structlog.warning` and proceed (driven by a settings flag). This is the per-package realization of risk R1. The set `used` must include `closeness_tier`/`goal_difference_bonus`/`exact_and_toto_stack` only when they are non-None so a confirmed-minimal ruleset isn't blocked by unused disputed fields.

**D. Grid mechanics & gotchas.**

- `grid.matrix` is `(max_goals+1) x (max_goals+1)`; iterate all cells for the EV sum. Candidate picks should be drawn from the **same grid support** (0..max_goals each), but in practice the EV-optimal pick is almost always within `home,away ≤ 4`; allow `points_clamp_max_goals` to bound the candidate search for speed (the EV *sum* still ranges over the full grid).
- Validate `abs(sum(matrix) - 1.0) < 1e-6` (raise `DegenerateGridError` otherwise) — WP2 should normalize, but defense-in-depth: no silent failures.
- `grid.source` (`MARKET`/`HISTORY`/`BLEND`) is passed straight through to `ScorelinePick.grid_source` for the audit trail; WP3 is indifferent to provenance (the [WP2 MatchProbabilityProvider](../02-repo-skeleton.md) abstraction is the whole point).
- Ties in EV (rare with float grids; common on degenerate uniform test grids): break deterministically — prefer the lower total goals, then home-favored — so tests are reproducible. Record the tie in `provenance`/log.

**E. The standings coupling (the key open design decision — see §7).** Group-standings points (`standings_per_position`, e.g. 25/position max 100/group — DISPUTED vs a progression ladder, [brief §1](../01-research-brief.md)) depend on the *joint* set of 6 chosen scorelines, because they determine the implied final table (points, then goal difference, then goals — and for the 2026 tournament the official tiebreaker chain adds head-to-head and FIFA ranking, but the *Scorito* standings score only needs final-position correctness). So per-match EV-optimal picks can be **jointly suboptimal**: picking a slightly-less-likely scoreline in one match can make the implied table much more likely to match reality and earn standings points.

- **Proposed two-stage approach (provisional):**
  - *Stage 1* — independent per-match argmax (`pick_match`) → a baseline set + per-match `ev_surface`.
  - *Stage 2* — coordinate-ascent **local search** within each group (6 matches are independent across groups, so optimize group-by-group; 12 small subproblems). At each step, consider swapping a match's pick to one of its `top_alternatives` (or any cell within a small EV-loss budget), recompute the group's **total EV = Σ match-EV + E[standings points]**, and keep the swap if total EV improves. `local_search_iters` caps work.
  - `E[standings points]` for a group requires `P(final position | chosen scorelines)`. With 6 matches each having a full `ScoreGrid`, the joint table distribution can be **enumerated/MC-sampled** over results: for the MVP, **sample** N joint outcomes (`standings_samples`, e.g. 5–20k) from the 6 grids, compute the resulting table + the points the *chosen* scorelines' implied table would earn, average. (Exact enumeration is feasible if grids are clamped small, but MC is simpler and parallel.) NOTE: a chosen scoreline implies a *fixed* predicted table; standings points are scored by how often the *actual* table matches that prediction's positions — so we score the *predicted* table against sampled *actual* tables. Be precise about this in code + docstring.
  - The expensive part is recomputing standings-EV per swap; cache the sampled actual-table distribution per group once (it depends only on the grids, not on our picks), then scoring a candidate predicted-table against it is cheap.
- **Cheaper alternative for the MVP fallback:** `coupling_mode="off"` ships the naive independent picks (still correct, just leaves standings-EV on the table). The acceptance test (§5) requires the coupled mode to **beat** naive on a fixture, but the deadline-safe artifact is the naive one.

**F. Performance.** 72 matches × (≤15+1)² ≈ 18k cells per EV-surface; trivial. The standings MC dominates: 12 groups × N samples × 6-match table compute. Keep N modest, vectorize with numpy if available (allowed in this package; it is NOT in `contracts`). Use Common Random Numbers across candidate swaps within a group for low-variance comparisons (brief §4 CRN principle) so the local search doesn't chase MC noise.

---

## 5. Acceptance criteria (checkable by the overnight loop)

1. **Argmax correctness on synthetic grids.** Given hand-built grids with a known EV-optimal pick (constructed so the mode ≠ the EV pick), `pick_match` returns the EV pick, not the mode. Includes the canonical case where mode=1-1 (draw) but EV pick=1-0.
2. **Rule-agnosticism.** Flipping `exact_and_toto_stack` 0→1, toggling `closeness_tier`, and rescaling exact/toto (45/30 → 90/60) all recompute correctly with **no code change** — verified by parameterized tests asserting picks change exactly as the math predicts (and that the 45/30↔90/60 rescale leaves *relative* picks unchanged per brief §1).
3. **Provisional gate fires.** With a `PROVISIONAL` value in a used field and strict mode, `pick_group_stage` raises `ProvisionalRulesError`; in non-strict mode it logs a warning and proceeds.
4. **Standings coupling improves total EV.** On a recorded group fixture, `coupling_mode="local_search"` yields `coupled_total_ev >= naive_total_ev` (strictly `>` on at least one designed fixture where a swap is favorable), and never produces an invalid pick (goals ≥ 0, within grid support).
5. **Output shape & invariants.** Exactly 72 `ScorelinePick`s for a full group draw; each has `expected_points >= 0`, `home_goals,away_goals >= 0`, `len(top_alternatives) == top_alternatives_k`, and `grid_source` echoes the input grid.
6. **Degenerate-input safety.** A grid not summing to 1 raises `DegenerateGridError`; a group missing matches raises `IncompleteFixtureError`. No silent failures.
7. **Determinism.** Same inputs + same seed ⇒ identical picks (tie-break + CRN seed fixed). The overnight loop can diff outputs run-to-run.
8. `uv run pytest packages/scorelines` is green; `ruff` + pyright clean.

---

## 6. Suggested validation / tests (with recorded fixtures)

**Fixtures** (in `tests/fixtures/scorelines/`, committed):

- `synthetic_grids.json` — small hand-built `ScoreGrid`s with analytically-known EV picks under a fixed `ScoringRules`; include the mode≠EV cases and a draw-trap case.
- `group_X_grids.json` — 6 real-ish `ScoreGrid`s for one group (can be derived offline from a WP2 fixture or generated from plausible (λ,μ)) + the matching `FixtureDraw` slice, for the coupling test.
- `scoring_rules_*.yaml` — minimal `ScoringRules` instances: `min` (exact/toto only), `stacked`, `with_closeness`, `ek2024_9060`, plus one with a `PROVISIONAL` used field for the gate test.

**What an offline test looks like:**

- Pure, no network, no LLM — WP3 consumes contract objects only. Load fixture grids → run optimizer → assert picks/EV against precomputed expectations. EV expectations for synthetic grids are computed independently in the test (a tiny reference Python sum) so the test doesn't just mirror the implementation — use a deliberately different summation order / formulation as the oracle.
- **Property tests** (hypothesis, optional): for random valid grids, `expected_points(best_pick) >= expected_points(any_other_pick)`; `expected_points(best_pick) >= expected_points(mode)`; coupled total EV `>=` naive total EV.
- **Sanity-panel snapshot:** assert the bias predicted by the brief — over many random favorite-vs-underdog grids, EV picks skew to 1-0 / 2-1 and away from 0-0/1-1 relative to the modal pick (a statistical assertion over the distribution of picks, not a single match).
- **Coupling regression:** a designed fixture where one match's 2nd-best scoreline raises group standings-EV more than it costs in match-EV; assert the coupler takes the swap and that `coupled_total_ev > naive_total_ev`.
- **Backtest hook (later, via [WP7 backtest](../02-repo-skeleton.md)):** score WP3's group picks against actual WC2022 group results using `RuleScoringResult.per_component["scorelines"]` and `["standings"]` to prove coupling helps on a *real* past tournament (1 sample — do not overclaim per risk R6).

---

## 7. Key OPEN decisions to research

- **[OPEN — KEY] Standings coupling strategy.** How to jointly optimize the 6 matches per group so total E[points] (match + standings) is maximized.
  - *Option A (provisional default): two-stage — independent argmax then per-group coordinate-ascent local search over `top_alternatives`.* Pro: simple, fast (groups independent), transparent, easy to bound (`local_search_iters`), degrades to naive cleanly. Con: local optimum; the standings-EV estimate is MC-noisy (mitigate with CRN).
  - *Option B: exact joint enumeration per group.* With grids clamped to ≤3-4 goals, a group's 6 results have a bounded joint space; enumerate candidate predicted-table vectors. Pro: globally optimal within the candidate set; exact standings-EV. Con: combinatorial blowup if not clamped; harder to keep rule-agnostic.
  - *Option C: ILP / DP over the table.* Frame as "choose 6 scorelines maximizing Σ match-EV + standings-EV". Pro: principled. Con: standings-EV is nonlinear in the joint picks (positions are an argsort) — not naturally linear; likely overkill for the deadline.
  - *Sub-question:* exact mechanics of `standings_per_position` (25/position-max-100 **vs** the progression-ladder 50/75/30/60/120 — [brief §1 DISPUTED](../01-research-brief.md)). The coupler's objective changes shape depending which is true; keep it config-driven (read `ScoringRules`), and have the research agent confirm against the in-app rules. Mark the standings scheme **OPEN/DISPUTED**.
  - *Sub-question:* does Scorito score the predicted *final table positions*, the predicted *points*, or per-team position correctness? This determines `standings_ev`'s scoring predicate. **OPEN** — confirm from in-app rules.
- **[OPEN] Closeness-tier predicate.** If `closeness_tier` exists ([brief §1](../01-research-brief.md), low corroboration), what is the band? Candidates: (a) correct result + correct goal difference; (b) correct result within ±1 total goals; (c) the rumored 1/1.5/3 multiplier ladder. Implement generically; research must confirm existence first (likely turns out **non-existent** — default `None`). Tradeoff: a real closeness tier shifts picks toward "safe" results (more 1-0/2-1, fewer high-variance exacts).
- **[OPEN] Stacking semantics.** `exact_and_toto_stack` default 0.0 (max, no stack) is *inferred medium-confidence*. If it turns out additive, EV picks shift slightly toward higher-exact-probability cells. Config-driven already; just needs the confirmation. Mark **DISPUTED**.
- **[OPEN] Candidate-pick support.** Search all grid cells vs clamp to `home,away ≤ 4`. Tradeoff: speed vs the (vanishingly rare) chance the EV pick is a high score. Default: clamp candidates, sum EV over full grid.
- **[OPEN — contract addition?]** Whether `ScorelinePick` needs a per-cell EV breakdown (`ev_breakdown: dict[tuple,float]`) for WP6's contrarian re-ranking, or whether `top_alternatives` + a side-channel `ev_surface()` call suffices. **Default: do NOT add to the contract**; expose `ev_surface()` on the service and let WP6 call it. Raise via "Open contract decisions" only if WP6 requires it.
- **[LOCKED] Use true E[points] over the full grid, never the mode.** (Gneiting/Heinrich, [brief §4](../01-research-brief.md).) Non-negotiable correctness invariant.
- **[LOCKED] Rule-agnostic config-driven kernel + provisional gate.** (Risk R1, [decision-log](../00-decision-log.md), [ADR-0005](../adr/ADR-0005-rule-agnostic-objective.md).) No hardcoded scoring numbers.
- **[LOCKED] Phase = GROUP for the 11 June entry; knockouts deferred per-round.** ([brief §5](../01-research-brief.md).) The kernel is phase-parameterized so WP6 reuses it later.

---

## 8. MVP vs upside split

**MVP — must ship by 2026-06-11 (group deadline):**

- `PointsFunction` rule-agnostic kernel (exact + toto + stack flag + optional gd/closeness, all config-driven) with the provisional gate.
- `pick_match` independent per-match EV argmax → 72 `ScorelinePick`s with `top_alternatives`. **This alone is a submittable, correct group entry.**
- `coupling_mode="local_search"` (Option A) with MC standings-EV — shipped if it passes the acceptance gate in time; otherwise `coupling_mode="off"` is the safe fallback and the local search lands the next night. The naive path is the deadline guarantee; the coupler is the EV upgrade.
- Full offline test suite (§6) green; deterministic output.

**Upside — after the deadline:**

- Option B exact joint enumeration / better coupler; CRN-tuned standings MC; hypothesis property tests.
- Knockout-phase scoreline picks (per-round, deferred — a structural edge per [brief §5](../01-research-brief.md)) reusing the phase-parameterized kernel.
- WP6 contrarian re-ranking hook: expose per-cell EV so [WP6 strategy](../02-repo-skeleton.md) can trade EV for leverage in a large public pool (objective P(win)/expected-rank, [decision-log D2](../00-decision-log.md)).
- [WP7 backtest](../02-repo-skeleton.md) integration proving coupling helps on WC2022/EURO2024 real group results (with the R6 single-sample caveat).
- Once the in-app rules are confirmed (`PROVISIONAL`→`VERIFIED`), re-run everything — by design a data edit, not a code change.
