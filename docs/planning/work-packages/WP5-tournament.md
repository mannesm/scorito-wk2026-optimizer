# WP5 — Tournament (`scorito_tournament`)

**Tier:** upside · **Deadline relevance:** NOT on the critical path for the 11 June 21:00 CET group-stage entry — the 72 scorelines (WP3) and group-stage topscorers (WP4) ship without it; `ChampionPick` can fall back to **market champion futures** (de-vigged outright odds) if WP5 is not ready. · **Depends on:** [WP0 contracts](WP5-tournament.md#references) (types), [WP2 match_model](WP2-match_model.md) (`ScoreGrid` per match + `MatchProbabilityProvider`), [WP1 data](WP1-data.md) (`FixtureDraw`, optional champion-futures odds). Consumed by [WP6 strategy](WP6-strategy.md) (champion EV, knockout staging) and [WP7 backtest](WP7-backtest.md) (sim validation vs market).

> **Status:** PROVISIONAL. All numeric/library choices below are overridable by the WP5 implementation agent. LOCKED items change package boundaries or the contract surface and must not be reversed without re-planning. This WP simulates the full 48-team WC2026 bracket via Monte Carlo to produce champion / reach-phase probabilities with uncertainty bands. It is the only package that reasons about the *whole tournament* rather than a single match.

---

## 1. Scope — does / does NOT

**DOES**

- Simulate the entire WC2026 bracket: 12 groups of 4 (72 group matches) → R32 → R16 → QF → SF → Final (+ optional 3rd-place playoff, off by default).
- Apply the **WC2026 qualification rule**: top 2 of each group (24 teams) **+ 8 best third-placed teams** → Round of 32, then single-elimination.
- Implement **group tiebreakers** and **best-thirds ranking + Annex C bracket-slotting** as **config-driven** logic (`config/tournament_2026.yaml`), because the exact order and slot table are MEDIUM-confidence (ESPN/FOX; need FIFA Regulations PDF — see [§7](#7-key-open-decisions-to-research)).
- Use the **strength-draw Monte Carlo methodology (research R4)**: draw each team's latent strength **once per simulation** from market-implied uncertainty, then simulate *all* matches and goal/topscorer attribution from that single draw, so cross-match and topscorer correlations are coherent (NOT independent per match).
- Support **Common Random Numbers (CRN)** so candidate entries / strategy variants are compared on the *same* simulated universes → low-variance comparison.
- Emit per-team `P(champion)`, `P(reach phase X)` for every phase, and **expected group standings** (per-team P(1st/2nd/3rd/4th), P(qualify)), each with **Monte Carlo uncertainty bands**.
- Provide a `champion_pick(...)` helper that maps the sim output (or market-futures fallback) into the contract `ChampionPick`.
- Expose the **per-simulation universe** (who reached which phase, who scored) as an optional stream/iterator so WP6 can compute its own pool-level / contrarian metrics over the *same* universes (CRN sharing across packages).

**Does NOT**

- Compute the per-match score grids (that is [WP2](WP2-match_model.md); WP5 *consumes* `ScoreGrid` or strength draws).
- Pick the 72 group scorelines (that is [WP3](WP3-scorelines.md)) or the topscorer slate (that is [WP4](WP4-topscorers.md)). WP5 produces probabilities; the *picks* are downstream.
- Decide the objective or model the opponent field / ownership (that is [WP6 strategy](WP6-strategy.md)). WP5 gives WP6 the raw `P(champion)` and the per-sim universes; WP6 turns them into an `Entry`.
- Fetch any data over the network (that is [WP1](WP1-data.md)). WP5 is deterministic given its inputs + RNG seed.
- Hardcode any Scorito scoring constant — champion-bonus value lives in `ScoringRules` (WP0) and is applied downstream by WP6.

---

## 2. Inputs / Outputs (contract types)

References point at [03-data-contracts.md](../03-data-contracts.md). **Do not invent parallel types**; new shared types go through an "Open contract decisions" note (see [§7](#7-key-open-decisions-to-research)).

### Inputs (consumed)

- `FixtureDraw` — the 12 groups (`groups: dict[str, list[TeamRef]]`) and the 72 group `Match`es. (WP0/WP1)
- `ScoreGrid` per group match (and, where odds exist, per drawn KO matchup) via the **`MatchProbabilityProvider`** Protocol from [WP2](WP2-match_model.md): `grid(match, odds) -> ScoreGrid`. KO matchups are not known a priori, so WP5 must be able to ask the provider for an arbitrary `(home, away)` grid — see [§7 OPEN: KO-grid generation](#7-key-open-decisions-to-research).
- `TeamRef` — canonical team identity (iso3) for all keys.
- (Optional) champion-futures `OddsSnapshot` / de-vigged outright probabilities for the **market-futures fallback** and for the calibration anchor in acceptance tests.
- `ScoringRules.champion_bonus` (WP0) — only to populate `ChampionPick.expected_points` in the helper; the bonus *value* is not WP5's concern.

### Outputs (produced)

- `TournamentForecast` — **NEW contract type** (proposed, see [§7](#7-key-open-decisions-to-research)) holding the aggregate probabilities + bands. Provisional shape:
  - `p_champion: dict[str, ProbBand]` (iso3 → prob with band)
  - `p_reach: dict[Phase, dict[str, ProbBand]]` (phase → iso3 → P(reach that phase))
  - `group_standings: dict[str, GroupStandingForecast]` (group → per-team P(rank k) + P(qualify))
  - `n_simulations: int`, `seed: int`, `crn_key: str`, `provenance: list[str]`
- `ChampionPick` (existing contract, [§5 of contracts](../03-data-contracts.md)) via the `champion_pick(...)` helper — `team`, `p_champion`, `expected_points = p_champion * champion_bonus`, `ownership_estimate` left `None` (WP6 fills it).
- (Optional, for CRN sharing) a `SimUniverse` iterator/stream — per-sim record of phase reached per team + per-match goals, consumed by [WP6](WP6-strategy.md) and [WP7](WP7-backtest.md). Keep this **in-memory / parquet**, not necessarily a frozen contract (it is bulk, not an integration boundary) — see [§7](#7-key-open-decisions-to-research).

---

## 3. Public interface

Concise signatures (PROVISIONAL — names/shapes overridable). Lives in `packages/tournament/src/scorito_tournament/`.

```python
# interface.py
class TournamentSimulator(Protocol):
    def forecast(
        self,
        draw: FixtureDraw,
        provider: MatchProbabilityProvider,          # WP2; supplies ScoreGrid per matchup
        *,
        n_sims: int,
        seed: int,
        crn: bool = True,                            # reuse common random numbers
        config: TournamentConfig | None = None,      # tiebreakers + Annex C slotting
    ) -> TournamentForecast: ...

    def simulate(self, ...) -> Iterator[SimUniverse]: ...   # raw per-sim stream for CRN sharing

# service.py — concrete impl
class MonteCarloTournament:  # implements TournamentSimulator
    ...

# helpers (service.py / champion.py)
def champion_pick_from_forecast(f: TournamentForecast, rules: ScoringRules) -> ChampionPick: ...
def champion_pick_from_market(futures: DevigResult | dict[str, float],
                              rules: ScoringRules) -> ChampionPick: ...   # fallback path

# config.py  (pydantic-settings + a YAML-backed TournamentConfig)
class TournamentConfig(BaseModel, frozen=True):
    tiebreakers: list[TiebreakRule]      # ordered; e.g. [POINTS, GOAL_DIFF, GOALS_FOR, HEAD_TO_HEAD, FAIR_PLAY, FIFA_RANK]
    best_thirds_rank_keys: list[str]     # ordering keys for the 12 third-placed teams
    annex_c_slotting: dict[str, str]     # which set of qualifying-third groups maps to which R32 slot
    third_place_playoff: bool = False
    extra_time_draw_resolution: Literal["coinflip", "shootout_model"] = "coinflip"
```

`TournamentSimulator` is the Protocol WP6/WP7 import. `MonteCarloTournament` is the default backend. The market-futures fallback does NOT implement the simulator; it is a standalone `champion_pick_from_market` so WP6 can degrade gracefully when WP5 is absent.

---

## 4. Key implementation notes

Concrete facts pulled from [01-research-brief.md](../01-research-brief.md) (§2 format, §4 methodology) and [00-decision-log](../00-decision-log.md). Confidence cited where the objective depends on a disputed value.

**Format (LOCKED — Wikipedia, high confidence, brief §2):** 48 teams, 12 groups (A–L) of 4, 72 group matches; top 2 + 8 best thirds → R32 → R16 → QF → SF → Final, 104 matches total. Host home games are NON-neutral: **Mexico (Group A), Canada (Group B), USA (Group D)** — these flow from `Match.neutral` already set correctly by WP1 (martj42 flags verified). The sim must honor `Match.neutral` (and pass `neutral_venue` semantics through to the provider), NOT assume all-neutral.

**Strength-draw MC (LOCKED methodology, R4, brief §4):**

- Per simulation: draw **one** latent strength vector for all teams (sample market-implied uncertainty), THEN simulate every match and every goal attribution from that draw. This makes cross-match outcomes (a team's group result correlates with its KO run) and topscorer totals (a strong team's striker scores more) **coherent**. Do NOT sample each match independently — that mis-states variance for P(reach phase) / P(champion) (this is exactly risk **R4**).
- For the **market-anchored core** the per-match `ScoreGrid` already encodes the central estimate; the "strength draw" perturbs the central λ/μ (or the de-vigged probabilities) by a market-implied uncertainty. The brief is explicit: **parametric bootstrap of strength params is only coherent for the *trained* branch — for the market-anchored core, sample market-implied uncertainty instead** (brief §4 last bullet). See [§7 OPEN: uncertainty model](#7-key-open-decisions-to-research) for *how* to parameterize that perturbation.
- **MC error << model error:** prefer uncertainty propagation (the strength draws) over brute-force sim count. Report bands so over-claiming on a single point estimate is impossible (risk R6: 1 tournament = 1 sample). A few × 10⁴ sims is plenty for stable P(champion) to ~±0.5pp; do not chase 10⁶.

**Common Random Numbers (LOCKED principle, brief §4, R4):** when comparing candidate entries / strategy variants, drive them through the **same** stream of simulated universes (same strength draws + same per-match goal RNG). Variance of the *difference* collapses even if each absolute estimate is noisy. Implementation: seed a `numpy.random.Generator` (PCG64) per sim index deterministically (`seed` + sim index → child seed via `SeedSequence.spawn`), so WP6/WP7 can request "universe #k" reproducibly and share it. CRN is the headline acceptance test (variance reduction must be demonstrable).

**Match → goals within a sim:** sample a concrete `(home_goals, away_goals)` from the (possibly perturbed) `ScoreGrid` matrix (multinomial over the flattened grid). For KO matches, after the 120-minute result is sampled, resolve draws via `extra_time_draw_resolution` (default `coinflip`; brief §1 LOCKED: shootouts do NOT count toward recorded Scorito score but DO decide advancement — so the bracket needs *a* winner; a coin flip is unbiased and cheap, a shootout model is upside). Note the recorded-score nuance is a WP3/WP4/WP6 concern, not WP5's — WP5 only needs *who advances*.

**Qualification logic (the correctness core):**

- Group ranking by ordered `tiebreakers` from config. 2026 introduces **FIFA ranking** as a late tiebreaker (brief §2, MEDIUM — needs the FIFA Regulations PDF). Default provisional order: points → goal difference → goals for → head-to-head (points, then GD, then GF among tied) → fair-play → FIFA ranking → drawing of lots. Make the order a list so reordering is a config edit.
- **Best thirds:** rank the 12 third-placed teams by the same key set (`best_thirds_rank_keys`), take the top 8. C(12,8) = **495** possible combinations of which groups' thirds qualify; the **Annex C table** maps each qualifying-combination to specific R32 bracket slots so the bracket stays balanced. This table is MEDIUM-confidence (ESPN/FOX) and MUST be a config artifact — see [§7](#7-key-open-decisions-to-research). Edge cases (ties at the 8th-place cutoff, ties within best-thirds ranking) must be deterministic given the seed (apply the full tiebreak chain, then seeded drawing-of-lots).
- This logic is the **#1 source of subtle bugs** and is the focus of the hand-built unit cases in [§5](#5-acceptance-criteria)/[§6](#6-suggested-validation--tests).

**Library notes:** pure `numpy` for the hot loop (vectorize across sims where possible — e.g. all 72 group matches × N sims as array ops; the bracket is harder to vectorize, may stay per-sim). `penaltyblog` is NOT needed here (it produced the grids in WP2). No LLM at runtime. `structlog` for progress + a one-line summary (n_sims, wall time, top-5 champions vs market). Keep deps light; `contracts` + `numpy` + `pandas` (parquet for SimUniverse) only.

**No silent failures (house convention):** if the qualification config is internally inconsistent (e.g. Annex C table doesn't cover an observed best-thirds combination, or tiebreaker list empty), raise a typed `TournamentConfigError` — never silently fall back to an arbitrary slotting.

---

## 5. Acceptance criteria (checkable by the overnight loop)

1. **Qualification correctness — hand-built unit cases pass:**
   - A constructed group with a clean ordering ranks 1/2/3/4 correctly.
   - A group requiring each tiebreaker level resolves correctly (points-tie → GD → GF → H2H → fair-play → FIFA-rank), one test per level.
   - **Best-thirds edge cases:** an exact tie at the 8th/9th cutoff resolves deterministically per the config chain; a hand-built set of 12 thirds selects the correct 8.
   - **Annex C slotting:** for ≥3 distinct qualifying-third combinations, the resulting R32 bracket matches the config table and is structurally valid (no team plays itself; group winners/runners-up/thirds placed in legal slots; bracket is a complete single-elimination tree of 32).
2. **Probabilities are well-formed:** for every phase, `sum over teams P(reach phase) == expected count` (R32: 32, R16: 16, QF: 8, SF: 4, Final: 2, champion: 1) within MC tolerance; each `P` ∈ [0,1]; per-group `sum_k P(rank k) == 1` per team and `sum_team P(rank k) == 1` per rank.
3. **Champion probabilities sane vs market:** rank correlation (Spearman) between simulated `P(champion)` and de-vigged champion-futures ≥ a threshold (provisional ≥ 0.85), and no team's sim `P(champion)` deviates from market by more than a configured band (provisional: within the MC uncertainty band + a tolerance). This is a sanity check, NOT an edge claim (risk R2: market is the source of truth).
4. **CRN reduces comparison variance:** comparing two near-identical candidate entries, `Var(score_A − score_B)` under CRN is materially lower (provisional: ≥ 5× reduction) than under independent streams, on a fixed `n_sims`. Demonstrated in a test.
5. **Determinism:** same `(seed, n_sims, config, inputs)` → byte-identical `TournamentForecast` (modulo float formatting). Requesting "universe #k" twice yields the same universe.
6. **Graceful fallback:** with WP5 disabled, `champion_pick_from_market(...)` returns a valid `ChampionPick` from futures odds; WP6 integration does not error.
7. **Performance budget:** default forecast (provisional `n_sims = 5×10⁴`) completes in < ~60 s single-core on the dev container (tunable; not a hard gate, logged).

---

## 6. Suggested validation / tests (with recorded fixtures)

**Offline / deterministic — no network.** Tests live under `tests/unit/tournament/` and `tests/integration/tournament/`, mirroring the package; fixtures under `tests/fixtures/tournament/`.

- **Unit — qualification (the heart):** hand-built `FixtureDraw` + a tiny fixed `provider` stub returning deterministic `ScoreGrid`s (or directly-injected results) for each tiebreaker scenario and each best-thirds edge case. These assert *logic*, not statistics, so they are fast and exact. This is the highest-value test set.
- **Unit — Annex C slotting:** table-driven; for a list of `(qualifying_thirds_combination → expected R32 pairings)` taken from the config + a couple of independently hand-derived combinations, assert the produced bracket. Include a negative test: a combination missing from the table raises `TournamentConfigError`.
- **Integration — sanity vs market:** recorded fixture = a `FixtureDraw` for WC2026 + a snapshot of per-match `ScoreGrid`s (committed parquet/JSON, produced offline by WP2 from a recorded `OddsSnapshot`) + a recorded champion-futures snapshot. Run a modest `n_sims`, assert criteria 2 & 3. Recording these once and committing them keeps the test hermetic.
- **Backtest replay (cross-WP, lives in [WP7](WP7-backtest.md) but seeded here):** replay **WC2022** (martj42 has it) — feed point-in-time pre-tournament grids, simulate, compare `P(champion)`/`P(reach phase)` to the *actual* outcome only as a coarse reliability check (one tournament = one sample → cannot validate calibration of champion prob; document this, risk R6). Useful mainly to prove the qualification + bracket plumbing reproduces the real 2022 32-team bracket structure end-to-end.
- **CRN test:** two candidate "entries" differing in one champion pick; assert variance-reduction criterion 4 over repeated paired runs.
- **Property tests (hypothesis, optional upside):** random valid groups → invariants in criterion 2 always hold; bracket is always a complete tree.
- **Fixtures to record:** `wc2026_draw.json` (from WP1), `wc2026_grids.parquet` (from WP2, committed snapshot), `champion_futures.json`, plus synthetic hand-built groups inline in tests. Note WC2026 uses 32 teams in R32 vs WC2022's 16 in R16 — keep the 2022 replay fixture clearly a *legacy-format* case so the bracket builder is parameterized by config, not hardcoded to 2026.

---

## 7. Key OPEN decisions to research

The per-package deep-research/brainstorm agent should resolve these. Marked LOCKED vs OPEN with tradeoffs.

- **LOCKED — format & host non-neutrality** (Wikipedia high-confidence, brief §2). 48/12/72; top-2 + 8 thirds; MEX/CAN/USA home.
- **LOCKED — strength-draw-once-per-sim + CRN methodology** (brief §4, R4). Do not switch to per-match independent sampling.
- **LOCKED — market is the truth anchor** (R2): champion probs are sanity-checked against, not claimed to beat, market futures.
- **OPEN — exact group tiebreaker order (2026)** [MEDIUM, ESPN/FOX; need FIFA Regulations PDF, brief §2]. Default provisional: points → GD → GF → H2H(points/GD/GF among tied) → fair-play → FIFA ranking → lots. *Tradeoff:* tiebreakers only bite in a minority of sims, so the champion/reach probabilities are robust to small errors here; the group-standings forecast is more sensitive. Make it config; deep-research must lift the authoritative order from the FIFA Regulations PDF before the standings forecast is trusted.
- **OPEN — best-thirds ranking keys + Annex C bracket-slotting table** [MEDIUM; the C(12,8)=495 table, brief §2]. *This is the single most important WP5-specific research task.* Source the official Annex C table (FIFA Regulations PDF or a verified reproduction) and encode it in `tournament_2026.yaml`. *Tradeoff:* getting slotting wrong distorts every team's KO path → biases P(reach phase) and P(champion) for specific teams (a team mis-slotted into the "hard" half). High value to get exact. Until verified, flag the table `provisional` and surface a loud warning (mirror the WP0 provisional-gate pattern).
- **OPEN — how to parameterize "market-implied uncertainty" for the strength draw** [the core methodology knob; brief §4 says market branch must NOT use the trained-branch parametric bootstrap]. Candidates: (a) perturb de-vigged 1X2/total by a Dirichlet / logit-normal whose dispersion is calibrated so simulated champion-prob spread ≈ spread implied by movement in market futures; (b) draw a single per-team latent "form" offset (shared across that team's matches) from a normal with σ tuned to historical pre-tournament→outcome dispersion; (c) bootstrap over bookmaker disagreement. *Tradeoff:* (a)/(c) stay market-faithful but are fiddly to calibrate; (b) gives the cleanest cross-match correlation (one offset per team per sim) and is the most natural fit for "draw strength once per sim" — **provisional lean: (b), with σ calibrated so champion-prob bands roughly match market-futures movement.** Must avoid double-counting variance already in the grid.
- **OPEN — KO-grid generation for matchups with no live odds** [depends on WP2 surface]. Group-stage grids come from live odds; KO matchups are unknown until drawn, so most have no market. Options: (i) WP2's **history fallback** (Dixon-Coles) for arbitrary `(home, away)`; (ii) derive a grid from the two teams' inverted strength (λ/μ) using the same fixed-ρ machinery as WP2. *Tradeoff:* (i) reuses an existing, tested path; (ii) keeps KO matches consistent with the per-sim strength draw (preferred for coherence). Coordinate with [WP2](WP2-match_model.md) so the `MatchProbabilityProvider` can serve an arbitrary matchup from strength params. **Provisional lean: (ii).**
- **OPEN — extra-time/penalty resolution in KO** [LOCKED fact: shootouts don't count toward recorded Scorito score (brief §1) but DO decide advancement]. Default `coinflip` (unbiased, cheap); upside: a shootout/extra-time model. *Tradeoff:* coin flip adds noise but is unbiased w.r.t. P(reach); a model could use strength but adds calibration burden for marginal accuracy. Keep config-switchable.
- **OPEN — new contract type `TournamentForecast` (+ `ProbBand`, `GroupStandingForecast`) and the `SimUniverse` stream** [needs a contracts addition]. *Decision needed with [WP0 contracts](../03-data-contracts.md) and [WP6](WP6-strategy.md):* is `SimUniverse` a frozen contract or an internal bulk artifact (parquet) referenced by path? Lean: `TournamentForecast` is a real frozen contract (integration surface to WP6); `SimUniverse` is bulk, exposed via iterator + optional parquet, NOT a per-row pydantic model (perf). Must be raised as an "Open contract decisions" note per the contracts-doc rule.
- **OPEN — 3rd-place playoff** [does Scorito score it? unknown]. Off by default; turn on only if WP0 rules say it scores.
- **OPEN — default `n_sims` & variance budget** [perf vs precision]. Provisional 5×10⁴; deep-research should set it from the observed MC std-error of champion prob vs the wall-time budget in the overnight loop.

---

## 8. MVP vs upside split

**WP5 as a whole is upside (TIER = upside).** It is NOT required for the 11 June 21:00 CET group-stage submission: WP3 supplies the 72 scorelines and WP4 the group topscorers, and `ChampionPick` falls back to **market champion futures** via `champion_pick_from_market(...)`. So the minimum that must exist *for the deadline* is only the fallback helper, not the simulator.

**Minimum to "ship" WP5 itself (smallest correct, useful unit):**

- Strength-draw-once-per-sim Monte Carlo of group stage + bracket with **correct qualification logic** (top-2 + best-8-thirds + provisional Annex C slotting), producing `P(champion)` and `P(reach phase)` + bands.
- CRN support with a demonstrated variance-reduction test.
- `champion_pick_from_forecast` + `champion_pick_from_market` (fallback).
- Hand-built qualification unit cases (criterion 1) green; sanity-vs-market integration test (criteria 2–3) green.
- `tournament_2026.yaml` with provisional tiebreakers + Annex C table, all flagged `provisional` with a loud warning.

**Upside / later:**

- Verified Annex C table + tiebreaker order from the FIFA Regulations PDF (flips config from `provisional` → `verified`).
- Calibrated market-implied-uncertainty model for the strength draw (vs a crude default σ).
- KO-grid generation that stays coherent with the per-sim strength draw (OPEN lean (ii)) instead of plain history fallback.
- Shootout/extra-time model instead of coin-flip.
- `SimUniverse` stream wired into [WP6](WP6-strategy.md) for pool-level P(win)/contrarian computation over shared CRN universes, and into [WP7](WP7-backtest.md) for the WC2022 replay.
- Vectorized hot loop for 10⁵–10⁶ sims if precision demands.
- 3rd-place playoff if it scores.

---

## References

- Cross-WP: [WP0 contracts](../03-data-contracts.md) · [WP1 data](WP1-data.md) · [WP2 match_model](WP2-match_model.md) · [WP3 scorelines](WP3-scorelines.md) · [WP4 topscorers](WP4-topscorers.md) · [WP6 strategy](WP6-strategy.md) · [WP7 backtest](WP7-backtest.md)
- Grounding: [00-decision-log](../00-decision-log.md) · [01-research-brief](../01-research-brief.md) (§2 format, §4 methodology, R4/R6) · [02-repo-skeleton](../02-repo-skeleton.md) (`packages/tournament/`) · [03-data-contracts](../03-data-contracts.md) (`ScoreGrid`, `ChampionPick`, `FixtureDraw`, `Phase`, `TeamRef`)
- Config artifact owned here: `config/tournament_2026.yaml` (groups, hosts/non-neutral, tiebreakers, best-thirds keys, Annex C slotting, deadlines).
