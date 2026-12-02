# WP9 — Joint optimizer / contrarian engine (`scorito_jointopt`)

**Tier:** upside (POST-submission). · **Deadline relevance:** **NONE — does NOT touch the Thursday foreground.** WP9 is a brand-new package `scorito_jointopt` that plugs into the *existing* `Objective` hook via `ObjectiveContext.field_sim` and consumes an *extended* WP5 rich-universe CRN tensor. It is opt-in behind `objective="p_win"` / `"expected_rank"` **with a field model supplied**; the default `ev_points`/`expected_rank`-without-field path that ships the 11 June 21:00 CET group entry is byte-for-byte unchanged. By the central decomposition (ADR-0012) WP9 adds **≈ 0** expected points; its entire value is the **non-linear** `P(beat field)` / `E[prize]` functional for the national `klassement` and the small friends' subleague — i.e. it is the **contrarian engine**. · **Depends on:** [ADR-0012](../adr/ADR-0012-global-joint-simulation-optimizer.md) (the architecture), [WP5 tournament](WP5-tournament.md) (the CRN sim it extends: `simulate_one`, `SimUniverse`, `child_rng`, `TeamStrength`, `sample_scoreline`), [WP6 strategy](WP6-strategy.md) (the `Objective` Protocol + `ObjectiveContext.field_sim` hook + `StrategyService.build_entry(..., field_sim=...)`), [WP3 scorelines](WP3-scorelines.md) (reuses `couple_group`/`predicted_table`/`standings_ev`/`expected_points_for_pick`/`rank_surface`), [WP4 topscorers](WP4-topscorers.md) (per-player `E[goals]` → scoring-share map), [WP0 contracts](WP0-contracts.md) (`Entry`, `ScoringRules.points_for_match`/`per_goal_points`/`champion_bonus`, `ChampionPick.ownership_estimate`). The field-model data layer is co-specified with **ADR-0013** (see [§7](#7-open-decisions-to-research)).

> **Status:** PROVISIONAL. Every numeric/library/shape choice below is overridable by the WP9 implementation agent. LOCKED items change package boundaries or the contract surface and must not be reversed without re-planning. This WP is the global joint simulation optimizer: one swappable functional `J(entry)` evaluated over a rich-universe CRN tournament sample, unifying `E[points]` (recovers today's EV optimum) and `P(beat field)` / `E[prize]` (the contrarian regime). **It is strictly post-submission, knockout-phase / national-pool edge.**

---

## 1. Scope — does / does NOT

**DOES**

- **Extend the WP5 CRN stream to a RICH UNIVERSE** (a new `RichUniverse` emitted by a new `simulate_rich(...)` path, *additively, behind a flag*) that exposes what `simulate_one` already computes internally but then discards: per-match realized scorelines for the 72 group matches (+ KO where needed), the realized finishing order per group, the champion, and per-team goals. Player-level goals are attributed from team goals via a WP4-derived **per-player scoring share** `s_p`, drawn on the **same CRN stream** so universes stay paired.
- Provide a **universe-based entry scorer** `score_entry_on_universe(entry, universe, rules) -> float` that computes our Scorito total `S(e, ω)` in one sampled universe, reusing the **verified** rule kernels: `ScoringRules.points_for_match` for the 72 scorelines, `scorelines.standings_ev`/`predicted_table` on the universe's *realized* table for group standings, `ScoringRules.per_goal_points` × per-player goals for topscorers, and `ScoringRules.champion_bonus` for the champion. Vectorized over the `N`-universe tensor it yields a **score vector** `S_e ∈ ℝ^N` (the empirical distribution of our total).
- Provide a **field model** (the opponents): `FieldModel.sample(...) -> list[Entry]`-shaped opponent candidates, drawn from an ownership distribution, scored over the **same** rich-universe tensor → a field score matrix `F ∈ ℝ^{n_opp × N}`.
- Provide a **swappable functional** `J(entry)` over the universe sample: `ev` (= `mean_k S_e[k]`, recovers EV — a regression check), `p_win` (= fraction of universes where we strictly beat every field entry), `e_prize` (= expected prize under a parametrized tiered/tie-split table).
- Run a **local search** (coordinate ascent over the decision variables, warm-started from the EV entry) on **CRN-shared** universes, accepting a move iff `J` improves, mirroring `couple_group`'s accept-iff-improves shape — generalized from `Σ match EV + standings_ev` to an arbitrary `J`.
- Emit a `FieldSimReport` carrying `p_win`, `expected_rank`, `expected_prize`, leverage diagnostics, **Monte-Carlo SE bands**, and an explicit **R6 disclaimer** (field is unmeasured; `P(win)` is directional, never validated). Package it as the opaque object `StrategyService.build_entry(..., field_sim=report)` already routes to `ObjectiveContext.field_sim` and that `ExpectedRankObjective`/`PWinObjective` already read via `getattr(field_sim, "p_win")`.
- Populate the **existing** `ChampionPick.ownership_estimate` from the field model's champion-ownership.

**Does NOT**

- Does NOT touch the **Thursday foreground**: no change to `ev_points` assembly, the 72-scoreline pick path (WP3), the group-topscorer slate (WP4), champion calibration, or the fill-sheet. The EV `Entry` submitted before 11 June 21:00 CET is unaffected. (ADR-0012: WP9 EV gain = ~0.)
- Does NOT change the `Objective` Protocol, `ObjectiveContext`, or `StrategyService.build_entry` **signatures** — it produces the `field_sim` object those already accept. No strategy re-plumbing.
- Does NOT re-implement the per-match score grid (WP2) or de-vig odds (WP1/WP2), nor the qualification/tiebreaker logic (it **reuses** WP5's `rank_group` / WP3's `predicted_table` against *realized* tables).
- Does NOT fetch network data. The optional field-data ingest (Pouletips/Scorito/Radio Scorito) is an **ADR-0013 / WP1-pattern** loader, **separately** scoped; WP9's compute layer is offline + deterministic given the tensor + priors. (The robust first build uses a **market-derived focal-point prior** with no external scraping.)
- Does NOT claim a measured win probability. `P(win)`/`E[prize]` are directional, gated by an unmeasurable field (R6: 1 tournament = 1 sample).
- Does NOT bloat the lean WP5 path: `SimUniverse` / `forecast` (the champion-prob hot loop, 294 tests) stay untouched; the rich tensor is a sibling, in-memory/parquet bulk artifact, **not** a frozen per-row contract.

---

## 2. Inputs / Outputs (contract types)

References point at [03-data-contracts.md](../03-data-contracts.md) and the named in-repo surfaces. **Do not invent parallel types**; new shared types go through an "Open contract decisions" note (see [§7](#7-open-decisions-to-research)).

### Inputs (consumed)

- **The decision variables** = an `Entry` (or its pre-assembly pick lists): 72 `ScorelinePick`, the `TopscorerPick[]` set, and the `ChampionPick`. The EV `Entry` from WP6 is the **warm start**.
- **`TeamStrength`** map + the WP5 sim config (tiebreakers, Annex-C slotting, `rho`) — to run `simulate_rich`. Reuses `draw_perturbed_attacks_defences` / `sample_scoreline` / `expected_goals` exactly as `simulate_one` does.
- **Per-player `E[goals]` table** from WP4 (`TopscorerPick.expected_goals` / the anytime-scorer model) → normalized **per-team scoring share** `s_p ∝ E[goals_p]`, the only genuinely new modeling input. Penalty/set-piece flags (`Player.is_penalty_taker` / `is_set_piece_taker`) refine `s_p`; marketless players fall back to position-prior shares.
- **`ScoringRules`** — the verified kernel: `points_for_match`, `per_goal_points(phase, position)`, `champion_bonus`, `standings_per_position`/`standings_max_per_group` (via `standings_ev`). WP9 calls `assert_verified` on every field it scores (no provisional silently in the loop).
- **Field inputs** (ADR-0013, PROVISIONAL): either (a) a **market-derived focal-point prior** (no external dep — up-weight the market-modal scoreline, draws, the top-favorite champion/topscorer by a calibrated `kappa`), or (b) optional scraped tip-site proxy (Pouletips Monte-Carlo champion %, 45-player topscorer table, per-match recommended scorelines) tagged with a `confidence` flag. **(a) is the robust default; (b) is opt-in and gated.**
- **`PrizeTable`** (PROVISIONAL) — tiered payouts + tie-split for `e_prize`. Real Scorito structure unknown; parametrized + documented.
- **`Settings`** — `n_sims` (`N`), `n_opponents`, `objective`, `pool_profile` (`national` | `subleague`), `leverage` cap, top-k candidate width, RNG `seed`, `crn` flag.

### Outputs (produced)

- **`RichUniverse`** (new; bulk, NOT a frozen contract) — per ADR-0012:
  - `champion: str`
  - `reached: dict[str, Phase]`, `group_rank: dict[str, int]` (as `SimUniverse` today)
  - `group_tables: dict[str, tuple[str, ...]]` — realized finishing order per group (for `standings_ev`)
  - `match_scores: dict[tuple[str, str], tuple[int, int]]` — realized `(home, away)` goals, 72 group matches (+ KO if scored)
  - `team_goals: dict[str, int]` and/or `player_goals: dict[str, int]` (per-player via `s_p`)
  - Stored **struct-of-arrays** (numpy) keyed by sim index, or parquet — the WP5↔WP6 CRN handoff (the `TournamentSamples` OPEN item flagged in WP6 §7).
- **`FieldSimReport`** (new; the opaque `field_sim` object) — carries `p_win: float`, `expected_rank: float`, `expected_prize: float`, `mc_se: dict[str, float]` (Monte-Carlo SE per metric), `leverage_notes: list[str]`, `disclaimer: str` (R6). It exposes a **`.p_win` attribute** so the existing `_field_sim_p_win(field_sim)` reads it unchanged. (Shape-compatible with WP6's provisional `FieldSimResult`; reconcile names in [§7](#7-open-decisions-to-research).)
- An **optimized `Entry`** (the contrarian re-rank) — same `Entry` contract, with `objective` stamped, `p_win_estimate` populated, and `champion.ownership_estimate` filled. Returned via `JointOptimizer.optimize(...) -> (Entry, FieldSimReport)`, then handed to `StrategyService.build_entry(..., field_sim=report)` for assembly + stamping (no new strategy code path).

---

## 3. Public interface (provisional signatures)

Files (house layout): `interface.py` (Protocols), `config.py` (`JointOptSettings`), `universe.py` (`RichUniverse` + `simulate_rich` extension shim over WP5), `universe_scorer.py` (`score_entry_on_universe` + vectorized batch), `field.py` (ADR-0013 field model), `objective_fn.py` (the `J` functionals + `PrizeTable`), `optimize.py` (local search), `service.py` (`JointOptimizer`), `types.py`, `schemas.py`, `errors.py`, `dependencies.py`. Lives in `packages/jointopt/src/scorito_jointopt/`. Public API via `__all__`.

```python
# universe.py — extend WP5 (additive; SimUniverse / forecast untouched)
class RichUniverse(BaseModel):                 # bulk; frozen for safety, materialized as SoA for the loop
    champion: str
    reached: dict[str, Phase]
    group_rank: dict[str, int]
    group_tables: dict[str, tuple[str, ...]]   # realized finishing order per group
    match_scores: dict[tuple[str, str], tuple[int, int]]
    player_goals: dict[str, int]               # per-player via the s_p share map

def simulate_rich(
    fmt, strengths, tiebreakers, *, n_sims, seed, crn=True,
    scoring_shares: "ScoringShareMap", rho: float = -0.13, fifa_rank=None,
) -> Iterator[RichUniverse]: ...
#   reuses scorito_tournament.simulate_one's body (results[], _compute_table, rank_group,
#   the KO tree) but RETURNS the per-match scores + realized tables instead of discarding them;
#   CRN via the SAME child_rng(seed, k, crn).

class ScoringShareMap(BaseModel, frozen=True):  # WP4 E[goals] -> per-team normalized share s_p
    share: dict[str, float]                     # player_id -> s_p within their team (sums to ~1 per team)

# universe_scorer.py — the single source of truth for every objective
def score_entry_on_universe(entry: Entry, u: RichUniverse, rules: ScoringRules) -> float: ...
#   scorelines: rules.points_for_match(phase, pred_h, pred_a, *u.match_scores[mid])
#   standings : standings_ev-style points from predicted_table(...) vs u.group_tables[g]
#   topscorers: sum_p rules.per_goal_points(phase, pos_p) * u.player_goals[p_picked]
#   champion  : rules.champion_bonus.value if u.champion == entry.champion.team.iso3 else 0
def score_batch(entry: Entry, universes: "UniverseTensor", rules: ScoringRules) -> "NDArray": ...  # -> S_e in R^N

# field.py — the opponents (ADR-0013); robust default = market-derived focal prior
class FieldModel(Protocol):
    def sample(self, n_opponents: int, *, seed: int) -> list[Entry]: ...   # crowd-tilted opponent entries
    def champion_ownership(self) -> dict[str, float]: ...                  # team iso3 -> p_pick (-> ChampionPick.ownership_estimate)

class FocalPointFieldModel:        # no external data: tilt the de-vigged grid by kappa on focal points
    ...
class TipsiteFieldModel:           # OPTIONAL, gated: Pouletips/Scorito proxy override where available
    ...

# objective_fn.py — swappable J over the CRN universe sample
class PrizeTable(BaseModel, frozen=True):
    tiers: tuple[tuple[int, float], ...]   # (rank_threshold, payout); tie-split documented
def j_ev(S_e: NDArray) -> float: ...                                   # mean(S_e)  (recovers EV)
def j_p_win(S_e: NDArray, F: NDArray) -> tuple[float, float]: ...       # (P(beat field), mc_se)
def j_e_prize(S_e: NDArray, F: NDArray, table: PrizeTable) -> tuple[float, float]: ...

# optimize.py — local search, couple_group-shaped, on CRN-shared universes
def optimize_entry(
    entry0: Entry, universes: "UniverseTensor", field: NDArray, rules: ScoringRules,
    *, functional: str, candidates: "CandidateLists", leverage_cap: float, seed: int,
) -> tuple[Entry, "FieldSimReport"]: ...

# service.py — the single hook
class JointOptimizer:
    def optimize(self, entry0: Entry, *, objective: str, pool_profile: str,
                 field_model: FieldModel, ...) -> tuple[Entry, FieldSimReport]: ...

# schemas.py
class FieldSimReport(BaseModel, frozen=True):
    p_win: float                       # READ by scorito_strategy via getattr(field_sim, "p_win")
    expected_rank: float
    expected_prize: float
    mc_se: dict[str, float]
    leverage_notes: tuple[str, ...]
    disclaimer: str                    # R6: field unmeasured; P(win) directional, never validated
```

`JointOptimizer` is the package's single entry point. Its output `(Entry, FieldSimReport)` is consumed by the **existing** `StrategyService.build_entry(entry's picks, ..., field_sim=report)` — no Protocol change, no new strategy plumbing (ADR-0012 §"Integration path").

---

## 4. Key implementation notes

Concrete facts pulled from [ADR-0012](../adr/ADR-0012-global-joint-simulation-optimizer.md), the verified code surfaces above, and [01-research-brief](../01-research-brief.md). Confidence cited where a value is disputed/unmeasured.

- **The decomposition is the load-bearing fact (LOCKED, ADR-0012).** `S(e, ω)` is additive across the four categories; expectation is linear, so `argmax_e E[S]` decomposes into the per-component argmaxes we already ship, the only joint EV term being within-group standings (already handled by `couple_group`). **WP9's `J=ev` path MUST reproduce the additive optimum** (the one falsifiable acceptance check). Anyone proposing WP9 *for EV* is optimizing elegance, not points; say so in the report.
- **All value is in the non-linear functional + the field.** `P(rank=1)` / `E[prize]` depend on (a) the **joint score distribution** — cross-category co-movement (a strong team tops its group AND is your champion AND supplies your topscorer increases the variance of your total in the worlds where you're right, which is exactly what a win-seeking contrarian entry wants) and (b) the **field** (opponents). Variance/tail-shaping is the lever EV-argmax ignores; CRN makes the noisy `1[...]` objective optimizable.
- **EV by category sets the ceiling (verified entry):** match 1424 ≫ standings 721 ≫ topscorer 208 ≫ champion 33. **~90% of EV sits in the two LOWEST-separation categories** (everyone scores similarly on match + standings), so a contrarian tilt can only move rank via the small-separation, high-variance knobs (champion, a handful of topscorers, a few off-chalk scorelines). Net (R-OBJ, ADR-0012): **high, real lift on the small subleague win-prob; small, bounded lift on the 1M national pool.** Default the national path to **`e_prize` / `expected_rank` with MILD leverage**, never aggressive `p_win` (Clair & Letscher 2007). `pool_profile` drives the leverage clamp.
- **Rich universe = reuse, not rewrite.** `simulate_one` already computes `results` (per-match scores), `_compute_table`, `rank_group` (the realized order per group), the best-thirds + Annex-C slotting, the KO tree, and the `champion` — then throws away everything but `{champion, reached, group_rank}`. `simulate_rich` keeps the discarded artifacts. Share CRN via the **existing** `child_rng(seed, sim_index, crn)` so universe #k is identical across candidate entries (true paired comparison; the headline variance-reduction property WP5 already proves).
- **Standings coupling is FREE from realized tables.** `RichUniverse.group_tables[g]` is the realized order; our standings points in that universe = `standings_ev`-style scoring of our `predicted_table(...)` (from our 6 scoreline picks) against the realized order. `predicted_table` and `standings_ev` already re-implement the verified tiebreaker chain (H2H first) — they drop out of the universe scorer with zero new tiebreaker code.
- **Topscorer coupling is the one genuinely new modeling piece (R8 watch).** The tournament sim is team-level; Scorito topscorer scoring is per-player. Attribute team goals to players via `s_p ∝ E[goals_p]` normalized within team (penalty/set-piece flags refine it), drawn on the **same CRN stream**. This is the *only* channel that makes "strong team tops group AND your topscorer hits" a real joint event — and the main model risk. **Decision (OPEN, [§7](#7-open-decisions-to-research)):** strength-consistent per-match sampling of `s_p` (creates the tail) vs the simpler current scorer-market `E[goals]` (no coupling channel). Guard against degenerate picks: keep an `E[goals]` floor and the 4:2:1 multiplier guard from WP4 (R8). For EV the choice is irrelevant (`E[sum]=sum[E]` regardless of dependence); it only shapes `P(win)`.
- **Field model — THE OWNERSHIP PROBLEM (R-OBJ).** Scorito publishes **no** public pick-% / "meest gekozen" ownership (confirmed for WK2026, and not surfaced for WK2022/EK2024); the app's in-selection popularity (if any) is behind login + ToS and unverified. `odds = ownership` is **circular** (everyone sees the same odds). So:
  - **Robust default = `FocalPointFieldModel`** with **no external data**: take our de-vigged market grid as the crowd's rational core, then apply a **focal-inflation transform** — up-weight the market-modal scoreline, draws (vs the ~20% base rate), inflated decisive scores (3-0 over realistic 1-0), and the top-favorite champion/topscorer by a calibrated `kappa`. This captures the only genuine **behavioural** edge (over-concentration on focal points) that markets alone do not, with zero ingest and graceful degradation.
  - **Optional `TipsiteFieldModel`** (gated, ADR-0013 / WP1-pattern loader): scrape **Pouletips' Monte-Carlo tables** (champion %, 45-player topscorer table, per-match recommended scoreline+EV) — the single richest scrapeable proxy for the herd (the field reads and copies it). **CAVEAT:** it is itself bookmaker-odds-driven, so it correlates ~1:1 with our own grid → **low incremental signal**; its real value is identifying the **focal picks** the herd anchors on, not new probabilities. Scorito's blog + Radio Scorito RSS are **qualitative anchors only** (picks are in podcast audio, not text). Tag every field observation with a `confidence` flag (`measured` | `proxy_tipsite` | `qualitative_prior`). **Only add the scraper if the backtest A/B shows it moves win-prob beyond the focal prior.** Human sign-off + internal-use-only before any recurring scrape (ToS risk); never scrape the authenticated app.
- **CRN is mandatory (LOCKED).** `P(win)` differences between candidate entries are tiny; without CRN the comparison is pure sampling noise. Score our entry AND every field entry on the **same** rich-universe tensor; report Monte-Carlo SE bands on `J` so a leverage tilt can never pass on noise. Warm-start local search from the EV entry so `p_win`/`e_prize` only deviate where the field + tail justify it.
- **Local search reuses the `couple_group` pattern.** Coordinate ascent over the decision variables — per-match scoreline from its top-k EV candidates (`rank_surface` gives the ranked list), topscorer swaps, champion swaps — accepting a move iff `J` improves on the CRN-shared sample. Generalize `couple_group`'s `total_ev = Σ match EV + standings_ev` to an arbitrary `J` over `S_e` (and `F`). Champion is the single highest-leverage knob (locked at the deadline, 250 bonus) → a valid **MVP** is champion-only contrarian re-rank (ADR-0012 alternative), generalizing to all variables once the substrate exists.
- **No silent failures (house convention).** `p_win`/`e_prize` with **no field** is undefined — the objective must **refuse** (typed `FieldRequiredError`), never silently fall back to EV. Provisional rules in the scoring loop → raise (call `assert_verified`). A failed scrape → log the downgrade and fall back to the market focal-point prior (mirroring how `ExpectedRankObjective` already logs `expected_rank_leverage_inert`). Every contrarian number ships with its SE + the R6 disclaimer in `FieldSimReport`.
- **Performance / memory.** `N≈20k` universes × (72 matches + 48 teams) as struct-of-arrays fits in memory; that is the WP5 `n_sims` regime. Prefer uncertainty propagation (the strength draws) over brute-force sim count (MC error ≪ model error, R6). Pure `numpy`; no LLM in the hot loop (a cheap OpenRouter DeepSeek/Qwen call may parse messy tip-site HTML into the field schema per ADR-0007, but the optimizer stays deterministic after that one fetch).
- **One entry vs several entries gates the *invocation*.** With one entry, the EV-vs-contrarian conflict is a single global objective choice (`e_prize` + mild leverage is the sane default). With several entries, run `JointOptimizer` once per entry (EV entry + contrarian entry) and the conflict dissolves. This changes *how the optimizer is called*, not its design (ADR-0012/ADR-0013).

---

## 5. Acceptance criteria (checkable by the overnight loop)

1. **EV-recovery regression (THE falsifiable check):** with `functional="ev"` and no field, `optimize_entry` returns an entry whose `mean(S_e)` equals the EV-assembled entry's `expected_total_points` within MC tolerance, and the picks are unchanged (the additive optimum is a fixed point). This empirically confirms the decomposition (ADR-0012) — the only validation that does not depend on the unmeasured field.
2. **Universe scorer matches the verified kernel:** `score_entry_on_universe` on a hand-built `RichUniverse` equals an independent by-hand Scorito total — exact for scorelines (`points_for_match`, exact/toto take-higher), standings (`standings_ev` capped at `standings_max_per_group`), topscorers (4:2:1 `per_goal_points` × goals), champion (250 iff `u.champion == pick`). One test per category + one combined.
3. **Thursday foreground untouched:** WP5's `SimUniverse`/`forecast` and the 294 existing tests pass unchanged; the `ev_points` assembly and fill-sheet are byte-identical with WP9 installed. (Regression gate.)
4. **CRN paired comparison:** scoring two near-identical candidate entries on the rich tensor under CRN yields `Var(J_A − J_B)` materially below independent streams (provisional ≥ 5× reduction); requesting "universe #k" twice yields the identical `RichUniverse`.
5. **Field makes `P(win)` well-defined; absence refuses:** with a `FieldModel`, `j_p_win` returns `0 ≤ p_win ≤ 1` with a reported `mc_se`; with **no** field, `p_win`/`e_prize` raise `FieldRequiredError` (never a silent EV fallback).
6. **Leverage is monotone + clamped:** increasing leverage increases the variance of our rank distribution (directional check); `pool_profile="national"` clamps leverage below `"subleague"`; a tilt cannot exceed the configured cap.
7. **Existing hook works with zero strategy change:** `StrategyService.build_entry(..., field_sim=FieldSimReport(...))` stamps `p_win_estimate` and `champion.ownership_estimate` (via `_field_sim_p_win` / the report), with the `Objective` Protocol and `ObjectiveContext` unchanged.
8. **Determinism + provenance:** same `(seed, n_sims, config, inputs, field priors)` → identical `FieldSimReport` (modulo float formatting); the report carries `mc_se` and the R6 disclaimer string.
9. **Graceful field downgrade:** with the tip-site scrape disabled/failed, `FocalPointFieldModel` produces a valid field from the market grid alone, logging the downgrade.
10. `uv run pytest packages/jointopt` green; `ruff` + `pyright` clean; `__all__` exports only the public surface. **No `scorito backtest --gate` pass/fail claim on `P(win)`** (R6) — the gate covers the universe-scorer rule correctness, not pool rank.

---

## 6. Tests (recorded fixtures, offline)

**Offline / deterministic — no network.** Tests under `tests/unit/jointopt/` and `tests/integration/jointopt/`, mirroring the package; fixtures under `tests/fixtures/jointopt/`.

- **Unit — universe scorer (the heart):** hand-built `RichUniverse` fixtures, one per scoring category + a combined one, asserting `score_entry_on_universe` against by-hand totals (AC2). Include the exact/toto **take-higher** vs additive flag both ways (read from `ScoringRules`), and the `standings_max_per_group` cap.
- **Unit — EV recovery (AC1):** a small recorded EV `Entry` + a recorded rich tensor; assert `mean(S_e) == entry.expected_total_points` within tolerance and that `optimize_entry(functional="ev")` is a fixed point on the picks.
- **Unit — `simulate_rich` parity:** for a fixed `(seed, n_sims)`, the `champion`/`reached`/`group_rank` fields of `RichUniverse` equal the lean `SimUniverse` from `simulate_one` (additive-extension invariant); `match_scores` reproduce the per-group `_compute_table` and `rank_group` order.
- **Unit — CRN (AC4):** two candidate entries differing in one champion pick; variance-reduction assertion over repeated paired runs; "universe #k twice" identity.
- **Unit — functionals:** `j_ev` = `mean(S_e)`; `j_p_win` matches a brute-force `1[S_e > max_j F]` count with its SE; `j_e_prize` against a hand-computed `PrizeTable` + a tie-split case.
- **Unit — field model:** `FocalPointFieldModel` over a recorded de-vigged grid demonstrably shifts opponent mass onto draws / 3-0 / the favorite champion as `kappa` rises (directional); `TipsiteFieldModel` parses a recorded Pouletips HTML fixture into the field schema and a **schema/row-count assertion** guards site drift with fallback to the focal prior.
- **Unit — refusal + downgrade:** `p_win` with no field raises `FieldRequiredError` (AC5); failed scrape downgrades to focal prior with a logged warning (AC9); provisional rule in the loop raises.
- **Integration — hook (AC7):** end-to-end `JointOptimizer.optimize(...)` → `StrategyService.build_entry(..., field_sim=report)` → an `Entry` with `p_win_estimate` + `champion.ownership_estimate` set, `Objective`/`ObjectiveContext` untouched.
- **Regression (AC3):** assert the WP5 294-test suite + the `ev_points` fill-sheet are unchanged with WP9 installed.
- **Fixtures to record:** `rich_universe_small.npz`/`.parquet` (e.g. 1–2k draws from WP5), `ev_entry.json` (warm start), `scoring_shares.json` (WP4-derived `s_p`), `pouletips_field.html` (one recorded page) + its normalized `field_observations.json`, `prize_table.yaml` (parametrized, real structure DISPUTED), `scoring_rules.yaml` (verified). **Note:** `P(win)` calibration is **unbackable** on one tournament (R6) — the WC2022 replay (martj42) only exercises the universe-scorer plumbing end-to-end, never a win-rate claim.

---

## 7. Open decisions to research

The per-package deep-research/brainstorm agent + ADR-0013 resolve these. Marked LOCKED vs OPEN with tradeoffs.

- **LOCKED — WP9 adds ~0 EV; its value is `P(win)`/`E[prize]`** (ADR-0012 decomposition). Do not build a "cleverer EV optimizer" (ILP/joint argmax) — provably no EV gain.
- **LOCKED — additive extension of WP5; lean `SimUniverse`/`forecast` untouched** (protect the 294 tests + the hot loop). Rich tensor is bulk SoA/parquet, not a frozen per-row contract.
- **LOCKED — CRN + reported MC SE bands** (R6). Never claim a measured `P(win)`; every contrarian number ships with its SE + disclaimer.
- **LOCKED — robust default field = market-derived focal-point prior, no external scraping.** The scraper is opt-in, gated on the A/B.
- **OPEN — how many entries does the pool allow?** Check the pool's own rules. One entry → single global objective (`e_prize` + mild leverage default). Several → run the optimizer per entry (EV + contrarian).
- **OPEN — topscorer coupling channel.** Strength-consistent per-match `s_p` sampling (creates the cross-category tail that gives `P(win)` its lever; main new model risk; needs the player→team `s_p` map + penalty/set-piece refinement) vs the current scorer-market `E[goals]` (no coupling). *Tradeoff:* the former is the only way the joint event is real; the latter is simpler and EV-identical. **Lean: implement the `s_p` channel but flag it explicitly modeled, not ground truth.**
- **OPEN — field calibration `kappa`.** With no measured ownership, how much MORE concentrated than the market is the crowd on the favorite champion / draws / 1-0,2-0,3-0 / top-1 topscorer? Anchor `kappa` to public reasoning (tip sites say the favorite is "chosen by tens of percent", top-1 topscorer "by hundreds") as a prior with a confidence flag; run a **sensitivity sweep over `kappa` with CRN SE bands** rather than committing one number.
- **OPEN — prize table + tie-split.** Real Scorito national tiers are unknown; `e_prize` is only as good as the payoff curve (near-flat top-N → contrarianism near-worthless; winner-take-all → dominant). Parametrize `PrizeTable`, document the assumption, get the real curve if possible.
- **OPEN — `N` (sim count) + optimizer top-k width** for a stable `J` SE at acceptable runtime. Provisional `N≈20k`; set from the observed MC std-error of `J` vs the overnight wall-time budget.
- **OPEN — tip-site scraper (ADR-0013).** Pouletips structured tables are the richest scrapeable herd proxy but correlate ~1:1 with our grid (low incremental signal). Worth a one-time loader (WP1 pattern, write-once parquet, schema/row-count guard) only if the A/B shows lift beyond the focal prior. **ToS risk** → internal-use-only, no republish, low volume, human sign-off; never the authenticated app. Radio Scorito Whisper transcription: **not worth it** for the Thursday entry; possibly for KO rounds.
- **OPEN — contract name reconciliation:** WP6 §7 flagged the `TournamentSamples` (CRN handoff) and a provisional `FieldSimResult`. Decide whether `RichUniverse`/`UniverseTensor` is the promoted `TournamentSamples`, and unify `FieldSimReport` vs `FieldSimResult`. Raise an "Open contract decisions" note with [WP0](../03-data-contracts.md) + WP6.
- **OPEN — manual ownership capture near deadline:** does the Scorito app show per-pick "gekozen door X%" to logged-in users? If yes, a one-time MANUAL capture of champion/topscorer ownership (highest-value data) could replace the proxy — **check ToS first; no automated capture.**

---

## 8. MVP vs upside

**WP9 as a whole is upside (TIER = upside, POST-Thursday).** Nothing here is required for the 11 June 21:00 CET submission; the EV `Entry` ships without WP9.

**Minimum to "ship" WP9 itself (smallest correct, useful unit — the reusable substrate):**

- `simulate_rich` + `RichUniverse` (additive over WP5, CRN-shared, lean path untouched) and the `ScoringShareMap` from WP4 `E[goals]`.
- `score_entry_on_universe` + vectorized `score_batch` reusing the verified kernels, with the **EV-recovery regression** (AC1) green — this empirically validates the decomposition and is the only falsifiable check.
- `FocalPointFieldModel` (no external data) + `j_p_win`/`j_e_prize` with CRN SE bands.
- **Champion-only** contrarian re-rank (the single highest-leverage knob) wired through the existing `StrategyService.build_entry(..., field_sim=...)` hook, populating `p_win_estimate` + `ChampionPick.ownership_estimate`.
- `FieldSimReport` with the R6 disclaimer; full offline test suite (AC1–AC10).

**Upside / later:**

- Full local search over all 72 scorelines + topscorer set + champion (generalized `couple_group`), warm-started from EV.
- Strength-consistent per-player goal sampling (`s_p` channel) for the genuine cross-category tail.
- `TipsiteFieldModel` (Pouletips scraper, ADR-0013 / WP1 loader) — **only if** the backtest A/B shows lift beyond the focal prior; gated on ToS sign-off.
- Two-entry split (EV subleague + contrarian national) **iff** multi-team-per-user is confirmed.
- Calibrated `kappa` + real `PrizeTable` from verified sources; manual near-deadline ownership capture for champion/topscorer.

---

## References

- Architecture: [ADR-0012 global joint simulation optimizer](../adr/ADR-0012-global-joint-simulation-optimizer.md) (the contrarian engine) · ADR-0013 (field/ownership data — co-specified) · [ADR-0009 swappable objective](../adr/ADR-0009-swappable-objective.md).
- Cross-WP: [WP0 contracts](../03-data-contracts.md) · [WP3 scorelines](WP3-scorelines.md) (`couple_group`, `predicted_table`, `standings_ev`, `expected_points_for_pick`, `rank_surface`) · [WP4 topscorers](WP4-topscorers.md) (`E[goals]` → `s_p`) · [WP5 tournament](WP5-tournament.md) (`simulate_one`, `SimUniverse`, `child_rng`, `TeamStrength`, `sample_scoreline`, `expected_goals`) · [WP6 strategy](WP6-strategy.md) (`Objective`, `ObjectiveContext.field_sim`, `StrategyService.build_entry`).
- Verified code surfaces: `scorito_strategy.objective` (`ExpectedRankObjective`/`PWinObjective`/`_field_sim_p_win`), `scorito_strategy.interface.ObjectiveContext`, `scorito_strategy.service.StrategyService.build_entry`, `scorito_tournament.simulate` (`simulate_one`/`SimUniverse`/`child_rng`), `scorito_scorelines.standings_coupling` (`couple_group`/`predicted_table`/`standings_ev`), `scorito_scorelines.ev` (`expected_points_for_pick`/`rank_surface`), `scorito_contracts.scoring.ScoringRules` (`points_for_match`/`per_goal_points`/`champion_bonus`/`assert_verified`), `scorito_contracts.schemas` (`Entry`/`ChampionPick.ownership_estimate`).
- Design grounding (read-only): Hunter, Vielma & Zaman, "Picking Winners in Daily Fantasy Sports" (arXiv:1604.01455 — submodular `P(≥1 win)`, but a PORTFOLIO method; our case is likely 1 entry → use its objective framing, not its diversification machinery unless multi-team is allowed) · Clair & Letscher (2007), *Operations Research* 55(6) (expected-RETURN beats expected-score; the canonical citation for the `e_prize` functional) · Metrick (1996) / Niemi, Carlin & Alexander (2008, *CHANCE*) (crowd over-backs favourites → contrarian champion edge) · Glasserman, *Monte Carlo Methods in Financial Engineering* ch.4 (CRN / paired simulation) · Gneiting (2011) elicitability (the EV pick ≠ the mode; the universe scorer keeps the EV/argmax kernel).
- Field-data proxies (ADR-0013, PROVISIONAL): `pouletips.nl/wk-2026/scorito/` + `/topscorer/` (Monte-Carlo champion %, 45-player topscorer table, per-match recommended scorelines+EV) · `blog.scorito.com` (editorial focal picks; NO published ownership) · `feed.podbean.com/radioscorito/feed.xml` (RSS; picks in audio) · our own de-vigged grid (the backbone of the field model).
