# WP6 — strategy (scorito_strategy)

**Tier:** mvp (core E[points] assembly) + upside (field/contrarian P(win) sim) ·
**Deadline relevance:** This is the package that emits the **deliverable for 2026-06-11 21:00 CET** — it assembles the submittable `Entry` and the human-readable fill-sheet the user types into the Scorito app. The `ev_points` path MUST ship; the field-sim P(win) path is post-deadline upside. ·
**Depends on:** [WP0 contracts](WP0-contracts.md) (all types + `ScoringRules`), [WP3 scorelines](WP3-scorelines.md) (`ScorelinePick[]`), [WP4 topscorers](WP4-topscorers.md) (`TopscorerPick[]`), [WP5 tournament](WP5-tournament.md) (`ChampionPick` + per-team finish distributions, **upside only**), [WP2 match_model](WP2-match_model.md) (transitively, via the `ScoreGrid`s the above carry). Consumed by [WP8 orchestration](WP8-orchestration.md) (`pipeline.py` calls `strategy` last) and validated by [WP7 backtest](WP7-backtest.md) (`RuleScoringResult`).

> Status: **PROVISIONAL**. Technical choices are overridable by the per-package implementation/brainstorm agent. Locked items change package boundaries or the contract surface and need re-planning. Conventions per [00-decision-log](../00-decision-log.md): `uv` + Python 3.13, `pydantic-settings`, `structlog`, custom exception hierarchy, no silent failures, OpenRouter CHEAP for any runtime LLM.

---

## 1. Scope — does / does NOT

**Does**

- Own the **objective selector** (R3): a swappable `Objective` function/Protocol that maps candidate picks → a scalar score. Ships `ev_points` (MVP, additive expected points under the active `ScoringRules`). Adds `p_win` and `expected_rank` (upside, field-sim driven). Selection is config-driven (`Settings.objective` / `Entry.objective` string).
- **Assemble** the final `Entry`: take WP3 `ScorelinePick[]` (72 group scorelines), WP4 `TopscorerPick[]`, and a `ChampionPick`, reconcile them against `ScoringRules` (counts, phase), and emit one validated, frozen `Entry`.
- Compute the entry-level aggregates the contract requires: `expected_total_points` (always) and `p_win_estimate` (upside; `None` for the MVP `ev_points` path).
- Build the **champion pick**: MVP = market-futures fallback (`p_champion` from de-vigged outright odds via WP2/WP1); upside = consume WP5 tournament-MC `p_champion`. Apply `champion_bonus` to get `expected_points`. Optionally attach `ownership_estimate` when a contrarian objective is active.
- **(Upside) Field / ownership model + opponent-field Monte Carlo.** Build a synthetic opponent field from **qualitative crowd signals** (no real ownership data exists — see [§4](#4-key-implementation-notes)) + bookmaker futures as a weak prior. Simulate N opponent entries scored over the tournament MC with **Common Random Numbers (CRN)**; estimate `P(finish 1st)` and **expected prize / expected rank**. Choose the champion (and optionally tilt scorelines/topscorers) under `p_win` / `expected_rank`.
- Emit a **human-readable FILL-SHEET** (deterministic text, ordered for fast manual entry into the Scorito web/app) and a **SANITY PANEL** (top alternatives per pick, where we differ from chalk, per-component point budget).
- Define a **`SubmissionAdapter` Protocol** with a `ManualFillSheetAdapter` implementation now; a Playwright auto-submit adapter is a later optional layer (D1 — submission method decide-later).

**Does NOT**

- Does NOT compute per-match score grids or de-vig odds (that is [WP2](WP2-match_model.md)).
- Does NOT compute per-scoreline `argmax` EV (that is [WP3](WP3-scorelines.md)) or per-player topscorer EV (that is [WP4](WP4-topscorers.md)). WP6 consumes their outputs; it only re-aggregates and may re-rank the **champion** and apply field-sim leverage.
- Does NOT run the tournament bracket MC itself (that is [WP5](WP5-tournament.md)); the **opponent-field** MC reuses WP5's tournament-outcome samples (CRN) and only layers opponent entries + scoring on top.
- Does NOT define or mutate `ScoringRules` / `scoring_rules.yaml` (that is [WP0](WP0-contracts.md)); it only **reads** them and calls `assert_verified` on the fields it uses.
- Does NOT pull network data, write the `docs/runs/` snapshot, or own the CLI (those are [WP1](WP1-data.md) / [WP8 orchestration](WP8-orchestration.md) `reproduce.py` + `cli.py`).
- Does NOT actually submit by default (manual fill-sheet only; auto-submit is a later opt-in adapter).
- Does NOT make knockout-round topscorer/match picks for 11 June — those are deferred per round (structural edge per [01-research-brief §5](../01-research-brief.md)); GROUP `Entry` only sets `champion` + 72 group scorelines + group-phase topscorers.

---

## 2. Inputs / Outputs (contract types)

All types are defined in [03-data-contracts](../03-data-contracts.md) — **reference by name, do not re-declare**.

**Inputs (consumed)**

- [`ScoringRules`](../03-data-contracts.md#2-the-objective-scoringrules-scoringpy) — the objective constants; WP6 calls `.assert_verified(used_fields, strict=...)`.
- [`ScorelinePick`](../03-data-contracts.md#5-the-entry-schemaspy)`[]` from WP3 (each already carries `expected_points`, `grid_source`, `top_alternatives`).
- [`TopscorerPick`](../03-data-contracts.md#5-the-entry-schemaspy)`[]` from WP4.
- [`ChampionPick`](../03-data-contracts.md#5-the-entry-schemaspy) candidates — built here from either WP5 finish distributions or market outright `ScoreGrid`-equivalent futures.
- [`ScoreGrid`](../03-data-contracts.md#4-odds--match-probabilities-schemaspy)`[]` (all matches) and [`FixtureDraw`](../03-data-contracts.md#3-teams-fixtures-players-schemascrosswalkpy) / [`Match`](../03-data-contracts.md#3-teams-fixtures-players-schemascrosswalkpy) — needed by the field sim and for fill-sheet ordering (kickoff/group order).
- (Upside) **Per-team tournament finish distributions** from [WP5](WP5-tournament.md) — `p_champion` + the CRN sample tensor (tournament-outcome draws). **Contract addition needed** (see [§7](#7-key-open-decisions-to-research)).
- [`Settings`](../03-data-contracts.md) (`scorito_contracts.settings`) — `objective`, `strict_rules`, field-sim params (N opponents, leverage), pool-size/prize-table config.

**Outputs (produced)**

- [`Entry`](../03-data-contracts.md#5-the-entry-schemaspy) — the single deliverable. WP6 fills: `phase=GROUP`, `scorelines`, `topscorers`, `champion`, `objective`, `scoring_rules_digest`, `expected_total_points`, `p_win_estimate` (upside), `entry_hash`, `model_snapshot_ref` (the latter two may be stamped by WP8 `reproduce.py` — see [§7](#7-key-open-decisions-to-research) on the boundary).
- **FillSheet** (human-readable text/markdown) — **NEW lightweight type/string** produced by WP6, not a cross-package contract (rendered artifact). See [§3](#3-public-interface).
- **SanityPanel** (human-readable text/markdown) — NEW rendered artifact.
- (Upside) **FieldSimReport** — internal type with `p_win`, `expected_rank`, `expected_prize`, leverage diagnostics. Internal to WP6 unless WP7 wants to score it (see [§7](#7-key-open-decisions-to-research)).

---

## 3. Public interface

Files (house layout): `interface.py` (Protocols), `config.py` (`StrategySettings`), `service.py` (`StrategyService` assembly), `objectives.py` (the swappable objective functions), `field.py` (ownership model + opponent-field MC, upside), `fillsheet.py` (renderers), `submission.py` (`SubmissionAdapter`), `types.py`, `schemas.py`, `errors.py`, `dependencies.py`. Public API via `__all__`.

Concise, **provisional** signatures (contracts referenced by name):

```python
# objectives.py — the swappable objective (R3). Pure functions, no I/O.
class Objective(Protocol):
    name: str  # "ev_points" | "p_win" | "expected_rank"
    def score(self, candidate: "EntryCandidate", ctx: "ObjectiveContext") -> float: ...

def ev_points(candidate: EntryCandidate, ctx: ObjectiveContext) -> float:
    """MVP: sum of pick.expected_points across scorelines+topscorers+champion,
    each computed under ctx.rules. Deterministic, no sim."""

def get_objective(name: str) -> Objective: ...   # registry lookup; raises UnknownObjectiveError

# service.py — assembly
class StrategyService:
    def assemble_entry(
        self,
        scorelines: list[ScorelinePick],
        topscorers: list[TopscorerPick],
        champion: ChampionPick,
        rules: ScoringRules,
        *, objective: str = "ev_points",
    ) -> Entry: ...
    def expected_total_points(self, entry: Entry, rules: ScoringRules) -> float: ...

# field.py — UPSIDE: opponent field model + MC
class FieldModel(Protocol):
    def sample_opponents(self, n: int, draw: FixtureDraw, grids: list[ScoreGrid]) -> list[EntryCandidate]: ...

class FieldSimResult(BaseModel, frozen=True):
    p_win: float
    expected_rank: float
    expected_prize: float
    leverage_notes: list[str]

def simulate_field(
    ours: EntryCandidate, opponents: list[EntryCandidate],
    tournament_samples: "TournamentSamples",   # CRN from WP5
    rules: ScoringRules, prize_table: "PrizeTable",
) -> FieldSimResult: ...

# fillsheet.py — the deliverable renderers (deterministic text)
def render_fill_sheet(entry: Entry, draw: FixtureDraw) -> str: ...
def render_sanity_panel(entry: Entry, grids: list[ScoreGrid], rules: ScoringRules) -> str: ...

# submission.py — D1: manual now, auto-submit later
class SubmissionAdapter(Protocol):
    def submit(self, entry: Entry) -> "SubmissionResult": ...
class ManualFillSheetAdapter:        # MVP: writes/returns the fill-sheet, marks "submit by hand"
    def submit(self, entry: Entry) -> SubmissionResult: ...
# class PlaywrightAdapter(...)       # LATER optional layer — not built for the deadline
```

`EntryCandidate` / `ObjectiveContext` / `TournamentSamples` / `PrizeTable` are WP6-internal `types.py` models (not cross-package contracts) **except** `TournamentSamples`, which is the CRN handoff from WP5 and SHOULD be promoted to `contracts` (see [§7](#7-key-open-decisions-to-research)).

---

## 4. Key implementation notes

Concrete facts pulled from [01-research-brief](../01-research-brief.md) and [00-decision-log](../00-decision-log.md); confidence cited where the objective depends on a disputed value.

- **The objective MUST be rule-agnostic** ([brief §0, R1](../01-research-brief.md)). `ev_points` reads every constant from `ScoringRules`; before scoring it calls `rules.assert_verified(used_fields, strict=settings.strict_rules)`. The set of `used_fields` for the GROUP entry is exactly: `match[GROUP].exact/.toto`, `exact_and_toto_stack`, `standings_per_position` (if standings contribute and WP3 surfaces them), `topscorers[GROUP].count`, `topscorers[GROUP].per_goal`, `champion_bonus`. If any is `PROVISIONAL` and `strict=True`, **refuse to run** (raise, no silent fallback). Default `strict` per the user's call; ship `strict=False` + loud `structlog.warning` so an entry can still be produced before the rules are pasted, but stamp `Entry` provenance accordingly.
- **`expected_total_points` must match the scorer.** Compute it by summing `pick.expected_points` (already computed by WP3/WP4 under the same `ScoringRules`) **plus** champion EV. Do **not** re-derive EV from grids here (avoids two divergent EV implementations) — but assert the summed total is internally consistent. The **exact/toto stack** flag matters: `exact_and_toto_stack` (1.0 additive vs 0.0 take-higher) is DISPUTED ([brief §1](../01-research-brief.md), inferred not-stack, medium); WP3 owns the per-pick math, WP6 only sums — so WP6 stays correct under either flag as long as WP3 respected it. Add a guard test.
- **Champion pick is locked at the group deadline and cannot be changed mid-tournament** (`champion_bonus` ~250, medium-high confidence; "250 consistent across sources incl. EK2024 but possibly rescaled" — [brief §1](../01-research-brief.md)). This makes the champion a **high-variance, high-leverage** lever — it is the single most strategically important contrarian knob for the upside path.
- **THE OWNERSHIP PROBLEM (R-OBJ, [brief §5](../01-research-brief.md)):** Scorito publishes **NO public crowd-pick/ownership data**, and `odds = ownership` is **circular** (everyone sees the same odds; assuming the field = odds means we can't beat it by definition). So the field model is built from **qualitative crowd signals**, treated as fragile:
  - field **over-picks the favorite as champion** (herding on the bookmaker favorite) — model opponents as drawing champion with probability inflated toward the top-1/2 favorites vs the de-vigged outright distribution.
  - field **over-picks draws** vs the **~20% base rate** ([brief §4](../01-research-brief.md)) — opponents pick draws more often than EV-optimal.
  - field **over-picks inflated decisive scores (3-0) over realistic ones (1-0)** ([brief §4](../01-research-brief.md): "bias to low decisive scores over inflated; avoid over-picking draws").
  - **bookmaker futures = weak prior** for the field's champion/advancement beliefs.
  These are **tunable hyperparameters with no measured ground truth** — expose them in config, default conservative, and have the sanity panel print "where we differ from chalk" so a human can sanity-check the contrarian tilt.
- **CRITICAL OBJECTIVE NUANCE (R-OBJ, [brief §5](../01-research-brief.md), [decision D2](../00-decision-log.md)):** the user chose "large public pool → P(win)", BUT in a **1M+ tiered-prize national pool** (Scorito WK2022 ≈ 650k, EK2024 ≈ 1.1M entrants — [brief §5](../01-research-brief.md)) literal `P(finish 1st)` is **near-hopeless** and demands extreme variance. The sane large-pool target is **expected prize-EV / expected-rank with MILD contrarian leverage**; **aggressive contrarianism only fits a <50-entrant subleague** (Clair & Letscher 2007 — [brief §4](../01-research-brief.md)). Therefore:
  - default upside objective should be **`expected_rank` / expected-prize-EV**, NOT raw `p_win`, for the national pool;
  - expose a **`pool_profile`** setting (`national` vs `subleague`) that drives the leverage magnitude; `subleague` unlocks aggressive contrarianism, `national` clamps it.
  - `p_win` stays available (and is what WP7 / sanity reporting estimate) but is **not** the recommended national-pool default. Document this loudly so the implementation agent does not over-tilt.
- **Clair & Letscher (2007) expected-RETURN strategy** (models opponents + prize-sharing) beats expected-score even in large pools ([brief §4](../01-research-brief.md)) — this is the theoretical basis for the field sim. Prize-**sharing** matters: ties split a prize tier, so the prize table must encode tier boundaries + payouts (DISPUTED real structure — [decision-log open items](../00-decision-log.md)).
- **Common Random Numbers (CRN)** across our entry and all opponent entries ([brief §4](../01-research-brief.md)): score every entry against the **same** set of tournament-outcome draws so the comparison is low-variance. This means the field sim must consume WP5's **sample tensor**, not just summary `p_champion`. Parametric/market uncertainty: for the market-anchored core, sample **market-implied** uncertainty, not a parametric bootstrap of trained params ([brief §4](../01-research-brief.md)).
- **R4 (med):** independent-match assumption mis-states variance for P(finish top-N) ([brief §7](../01-research-brief.md)) — the field sim must score entries on **correlated** tournament samples (the WP5 MC already correlates matches via shared team strengths), not by summing independent per-match EVs.
- **R6 (med):** the backtest can validate per-match RPS but **NOT** pool-rank (1 tournament = 1 sample — [brief §7](../01-research-brief.md)). So the field-sim P(win) is **directional, not validated**; never claim a measured win probability. Sanity panel and `FieldSimResult.leverage_notes` must say so.
- **Submission (D1, [brief §5](../01-research-brief.md)):** Scorito is **web/app only — no CSV/bulk import, no public API found.** The fill-sheet is the real deliverable. Order it for **fast, error-free manual entry**: group-by-group then by kickoff within group, matching the Scorito UI ordering (confirm UI order — [§7](#7-key-open-decisions-to-research)); topscorers and champion in their own clearly-labeled sections; render `home X–Y away` with full display names + ISO3 to avoid ambiguity. A Playwright auto-submit adapter is a **later, optional** layer behind `SubmissionAdapter`; the in-app rules-capture (also Playwright — [brief §1](../01-research-brief.md)) may share that infra but is out of WP6 scope.
- **Runtime LLM:** WP6 needs none for the MVP. If used at all (e.g. to phrase the sanity panel), use OpenRouter CHEAP (DeepSeek/Qwen) via the shared `httpx` client (D4) — but prefer deterministic templated text so the fill-sheet is reproducible and diffable. **Default: no LLM in WP6.**
- **No silent failures / structlog:** every refusal (provisional rules, missing champion source, opponent-count mismatch, scoreline count ≠ 72) raises a typed error from `errors.py`; field-sim degradation (no WP5 samples → fall back to market-futures champion + `ev_points`) logs a loud warning and downgrades the objective, never silently.

---

## 5. Acceptance criteria (checkable by the overnight loop)

1. **Valid Entry:** `assemble_entry(...)` returns an [`Entry`](../03-data-contracts.md#5-the-entry-schemaspy) that passes Pydantic validation, has exactly **72** `scorelines` for `phase=GROUP`, a `topscorers` count equal to `rules.topscorers[GROUP].count.value` (DISPUTED 4 vs 6 — read from rules, do not hardcode), and a non-null `champion`.
2. **Contract round-trip:** the `Entry` serializes/deserializes (`model_dump_json` → `Entry.model_validate_json`) byte-identically; `frozen=True` respected.
3. **Fill-sheet matches the Entry exactly:** a test parses `render_fill_sheet(entry, draw)` back to (match_id, home_goals, away_goals) tuples + topscorers + champion and asserts a **set/sequence equality** with `entry` — zero drift, all 72 present, no duplicates. This is the headline correctness gate.
4. **Objective is swappable:** `get_objective("ev_points")` works with zero extra deps; `get_objective("p_win")` and `"expected_rank"` resolve; an unknown name raises `UnknownObjectiveError`. Swapping the objective changes only the `champion` (MVP) / tilt (upside) and the `Entry.objective` string + `p_win_estimate`, not the scoreline/topscorer count or schema.
5. **`expected_total_points` consistency:** equals the sum of component `expected_points` (+ champion) to within float tolerance; a regression test pins the value for a fixed fixture.
6. **Provisional-rule gate honored:** with `strict=True` and any used field `PROVISIONAL`, `assemble_entry` raises `ProvisionalRulesError`; with `strict=False` it produces the Entry and logs a warning (assert the log).
7. **Sanity panel renders:** `render_sanity_panel(...)` returns non-empty text containing the three required sections — top alternatives per pick, "where we differ from chalk", and a per-component point budget that sums to `expected_total_points`.
8. **Champion fallback path:** with no WP5 samples provided, `assemble_entry` still yields a valid Entry using the market-futures champion and `objective="ev_points"`, logging the downgrade (no crash).
9. **(Upside) Field sim runs offline:** `simulate_field(...)` on a recorded `TournamentSamples` fixture returns a `FieldSimResult` with `0 ≤ p_win ≤ 1`, `expected_rank ≥ 1`, finite `expected_prize`, and CRN applied (deterministic under a fixed seed).
10. `uv run pytest packages/strategy` is green; `ruff` + pyright clean; `__all__` exports only the public surface.

---

## 6. Suggested validation / tests (recorded fixtures, offline)

- **Fixtures (committed under `tests/fixtures/strategy/`):**
  - `scorelines_72.json` — a recorded WP3 `ScorelinePick[]` for the 2026 group draw (or a synthetic 72-match draw if WP3 not yet ready) with `top_alternatives` populated.
  - `topscorers_group.json` — a recorded WP4 `TopscorerPick[]`.
  - `champion_candidates.json` — de-vigged outright futures (market path) + a WP5 `p_champion` table (upside path).
  - `scoring_rules.yaml` (two variants: all-`verified` and one-`provisional`) to exercise the gate.
  - `tournament_samples.npz`/`.parquet` — a small recorded WP5 CRN tensor (e.g. 1,000 tournament draws) for deterministic field-sim tests.
  - `prize_table.yaml` — a sample tiered prize structure (real one DISPUTED).
- **Unit tests (offline, no network — `data` package isolates the network per [skeleton rationale](../02-repo-skeleton.md)):**
  - `test_assemble_entry_valid` — counts, phase, champion, validation (AC1/AC2).
  - `test_fillsheet_roundtrips_entry` — parse-back equality (AC3, the headline test).
  - `test_objective_registry` + `test_objective_swap_keeps_schema` (AC4).
  - `test_expected_total_points_matches_components` (AC5) + a guard for the exact/toto stack flag both ways.
  - `test_provisional_gate_strict_raises` / `_nonstrict_warns` (AC6).
  - `test_sanity_panel_sections_and_budget` (AC7).
  - `test_champion_fallback_without_wp5` (AC8).
  - `test_field_sim_crn_deterministic` + `test_field_sim_leverage_monotonic` — increasing leverage should increase variance of our rank distribution (directional check, AC9).
  - `test_contrarian_signals` — a hand-built 4-team toy field where the favorite-champion / draw / 3-0 over-pick signals demonstrably move opponent samples in the expected direction.
- **Property test:** for any valid inputs, `render_fill_sheet` then parse-back is the identity on the picks (Hypothesis over random valid Entries).
- **Golden-file test:** snapshot the rendered fill-sheet + sanity panel text for one fixed fixture and diff on change (catches accidental reordering/formatting drift that would slow manual entry).
- **(WP7 cross-check)** an integration test that feeds the assembled `Entry` to WP7's `RuleScoringResult` against a past event (WC2022 via martj42) to confirm the EV components are scorable end-to-end — but **do not** assert a pool rank (R6).

---

## 7. Key OPEN decisions to research (for the per-package deep-research / brainstorm agent)

- **[LOCKED] Manual fill-sheet is the default deliverable; auto-submit is later** (D1, [brief §5](../01-research-brief.md)). `SubmissionAdapter` Protocol with `ManualFillSheetAdapter` now.
- **[LOCKED] Objective must be swappable and rule-agnostic** (R3, R1). `ev_points` ships first.
- **[LOCKED] No real ownership data → field built from qualitative crowd signals + futures prior** (R-OBJ). Treat as fragile.
- **[OPEN — high] What objective ships as the recommended default?** `ev_points` (MVP-safe) vs `expected_rank`/prize-EV (sane national-pool upside) vs `p_win` (only sane for a <50 subleague). Tradeoff: `ev_points` is robust and validated-ish per match but ignores the pool; `p_win` is near-hopeless in 1M+ and demands extreme variance (R-OBJ, Clair & Letscher). **Recommendation: ship `ev_points` for 11 June; default the upside path to `expected_rank` gated by `pool_profile`.** Needs the **real pool size + prize/ranking structure** (decision-log open item) to set leverage.
- **[OPEN — high] Exact crowd-signal magnitudes** (how much does the field over-pick the favorite / draws / 3-0?). No ground truth (R-OBJ). Tradeoff: too-mild = no edge; too-aggressive = lose EV chasing phantom contrarianism. Resolve via: literature priors, a small human survey, or sensitivity analysis (report the win-prob curve vs leverage rather than committing to one number).
- **[OPEN — high] WP5↔WP6 CRN handoff contract.** Field sim needs the **per-draw tournament-outcome tensor**, not just `p_champion`. Decide the `TournamentSamples` shape (per match scoreline? per team finish position? both?) and promote it to `contracts`. **Contract addition needed.** Tradeoff: a fat tensor is memory-heavy but lets us score arbitrary entry components on identical draws (true CRN); a thin summary is cheap but breaks CRN for scorelines/topscorers.
- **[OPEN — med] Prize table / tie-splitting model.** Real Scorito tiered prize structure is unknown (decision-log open). Expected-prize-EV needs payouts + tier boundaries + tie-split rules (Clair & Letscher prize-sharing). Provisional: a parametrized `PrizeTable` with a few tiers; document the assumption.
- **[OPEN — med] entry_hash / model_snapshot_ref ownership boundary.** Does WP6 stamp them or WP8 `reproduce.py`? [Contract](../03-data-contracts.md#5-the-entry-schemaspy) lists them on `Entry`; [skeleton](../02-repo-skeleton.md) gives `reproduce.py` to WP8. **Recommendation: WP6 leaves them empty/placeholder; WP8 stamps on write.** Confirm with WP8 spec. **Contract note.**
- **[OPEN — med] Scorito UI input order** for the fill-sheet (group order? chronological? topscorer/champion screen order?). Resolve from the in-app capture (same Playwright pass as the rules — [brief §1](../01-research-brief.md)). Provisional: group A→L, kickoff order within group.
- **[OPEN — med] Does WP6 ever re-rank scorelines/topscorers under a contrarian objective, or only the champion?** Tradeoff: champion-only tilt is simple, low-risk, and captures most leverage (champion is locked + high-bonus); full re-ranking of 72 scorelines under field-sim is powerful but expensive and fragile (R4/R6). **Recommendation: MVP = champion-only leverage; full re-ranking is a stretch upside.**
- **[OPEN — low] Should `FieldSimResult` be a `contracts` type** so WP7 can score/report it? Provisional: keep internal until WP7 asks.

---

## 8. MVP vs upside split

**MVP — must ship by 2026-06-11 21:00 CET (the GROUP deadline):**

- `Objective` Protocol + registry + **`ev_points`** (deterministic, additive expected points under `ScoringRules`).
- `StrategyService.assemble_entry` producing a valid `Entry` (72 scorelines + group topscorers + champion) with `objective="ev_points"`, `expected_total_points`, `p_win_estimate=None`, the provisional-rules gate, and the champion from **market outright futures** (no WP5 dependency).
- `render_fill_sheet` (ordered, parse-back-exact) + `render_sanity_panel` (3 sections).
- `SubmissionAdapter` Protocol + `ManualFillSheetAdapter`.
- Full offline test suite (AC1–AC8, AC10) with recorded fixtures.
- This path **has zero dependency on WP5** so it cannot be blocked by the tournament-sim package.

**Upside — after the deadline (or in parallel if WP5 lands early):**

- Field / ownership model (`FieldModel`, crowd-signal opponent sampling) + opponent-field MC with **CRN** consuming WP5 `TournamentSamples`.
- `p_win` and `expected_rank` / expected-prize objectives + `pool_profile`-driven leverage (mild for national, aggressive for subleague).
- `p_win_estimate` populated on the `Entry`; `FieldSimResult` + leverage diagnostics in the sanity panel.
- Champion (and optionally scoreline/topscorer) **contrarian re-ranking** under the field objective.
- (Further upside, separate work) Playwright `PlaywrightAdapter` auto-submit behind the existing `SubmissionAdapter`.
