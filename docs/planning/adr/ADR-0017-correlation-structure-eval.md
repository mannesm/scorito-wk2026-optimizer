# ADR-0017 — Correlation structure: fixed-ρ Dixon-Coles vs richer goal models (DROP for the EV path)

**Status:** Proposed

**Date:** 2026-06-09

**Relates to:** [ADR-0003](ADR-0003-market-anchored-primary.md) (we INVERT from de-vigged market odds, not fit
history), [ADR-0004](ADR-0004-multiplicative-devig.md), [ADR-0008](ADR-0008-fixed-global-rho.md) (fixed global ρ;
free ρ per match is under-identified). All choices below are **provisional**.

---

## Context

Our score grid uses **fixed-global-ρ Dixon-Coles** (ρ ≈ −0.13). A recurring question: would a **richer
correlation model** — penaltyblog's `WeibullCopulaGoalsModel` (Weibull-count + Frank/Gaussian copula),
`BivariatePoissonGoalModel` (shared λ₃), `NegativeBinomialGoalModel` (overdispersion), `ZeroInflatedPoisson`, or
a **per-match ρ** — beat fixed-ρ DC for the **scoreline-exact (45·r)** and **group-standings** EV, given that we
**invert from de-vigged market 1X2 + O/U**?

### What the numerical experiment found

We reproduced the production inversion (`scorito_match_model.invert`: `tau()`, `dixon_coles_matrix`,
`invert_to_lambdas`, `grid_from_devig`) across **5 representative de-vigged WC scenarios** and measured, under
**GROUP scoring** (45 exact / 30 toto, **non-stacking — take the higher**):

| Quantity | Result |
|---|---|
| Fixed-ρ draw error vs the de-vigged inputs | ~0.026 worst case (extreme favorite, high total); ~0.005–0.008 typical |
| Freeing ρ per match drives draw error to | ~0.0001 — **but ADR-0008 forbids it** (only 3 market constraints → under-identified) |
| **EV-maximizing scoreline pick: fixed-ρ grid vs per-match-ρ-optimal grid** | **IDENTICAL in every scenario tested** |
| EV gap between the two grids | **< 0.1 points / match** (e.g. 24.80 vs 24.84) |
| Top exact-score cell probability | only ~0.14–0.18 (the exact-score distribution is intrinsically diffuse) |
| `max_goals` truncation | `max_goals=10` already captures ~1.0 of the mass; 15 changes P(2-0) by < 1e-4 — non-issue |

### Why this is structural, not a coincidence

Because we **invert to the market's 1X2 + O/U**, **every candidate grid already agrees on the result and total
probabilities.** The correlation structure can only **re-allocate mass *within* a margin**; it cannot move the
result or total distributions the market has already pinned. And the exact-score distribution is **intrinsically
diffuse** (top cell ~0.14–0.18), so the achievable scoreline-exact lift is **capped regardless of model**.

- **Scoreline-exact (45·r):** the argmax pick is unchanged; the EV difference is sub-0.1 pt/match noise.
- **Toto (30·r, correct result):** a **pure function of 1X2**, which the market already pins → **zero**
  correlation sensitivity by construction (and toto carries larger expected mass than exact).
- **Group standings:** depend on the realized table (points → GD → goals), i.e. on margin/result distributions
  the market already pins → **even less** sensitive to the copula than the exact score.

### The competitive angle makes it worse

All of this touches **match + standings = ~90% of EV**, the two **lowest-separation** categories (everyone scores
similarly there). So even a real micro-gain would be **un-leveraged** competitively. The win-probability lever
lives in the contrarian / P(rank=1) path (ADR-0012 / WP9), which is **orthogonal** to correlation structure.

### Feasibility — easy mechanically, but a deeper mismatch

penaltyblog 1.11.0 already ships these models with the **same `.fit()`/`.predict(max_goals)` API** as the
`DixonColesGoalModel` we use in `match_model/history.py`, so a swap is mechanically trivial. **But they are
HISTORY-fit PREDICTORS**, whereas our **primary path INVERTS** (λ, μ) from market odds at **fixed shape**. To put
a copula in the **primary** path we would have to re-derive an inversion that solves for (λ, μ) under a copula
dependence held fixed — re-opening **exactly the ADR-0008 identifiability wall** (3 market constraints cannot fit
λ, μ **and** a free dependence parameter). The copula models are therefore a clean drop-in only for: (a) the
**marketless FALLBACK**, and (b) **re-estimating the single global dependence constant**. (Copula/bivariate paths
are also slower and less battle-tested in our repo; they would need the scipy ≥1.14 read-only-buffer workaround
noted in the penaltyblog skill.)

---

## Decision

**DROP a richer correlation model for the EV path.** Keep **fixed-global-ρ Dixon-Coles** and the current relaxed
reproduce tolerances as-is. The ~3% draw error is a **cosmetic reproduce-check artifact, not an EV leak**, and
must **not** be chased by adding model complexity.

Keep **one** small, optional, **post-Thursday** follow-up, framed as a **confirming diagnostic**, not a model
swap:

### 1. Cheap diagnostic (not the model swap), only if pursued at all

1. Relax `scorito_data`'s historical-odds budget guard (`OddsBudgetExceededError`, `data/odds.py`) now the paid
   tier exists; fetch WC2022 closing 1X2 + O/U (cache write-once, ADR-0006).
2. In `scorito_backtest`, wire WP7 `vs_market_rps` **and add an exact-score calibration leg**: for each
   historical match build the fixed-ρ grid via `scorito_match_model.invert.grid_from_devig`, bin predicted
   exact-cell probabilities vs realized scorelines, compute exact-score RPS/Brier. Add a one-line assertion that
   the **toto/1X2 EV has zero correlation sensitivity** (it is pinned by the market).
3. Compare against a `WeibullCopulaGoalsModel.predict` grid (history-fit) on the **same** matches.

### 2. Decision rule (pre-committed)

**Act only if** the copula exact-score Brier beats fixed-ρ by a margin that, run through
`scorito_scorelines.ev.expected_points`, **changes the argmax pick on > 5% of matches.** The in-repo experiment
predicts it will **not**.

### 3. The single justified change, if any

Re-estimate the **single GLOBAL ρ / dependence constant** from a copula or NegBin fit on the same martj42 history
and store it as a **config value** — respecting ADR-0008 (one global shape, not per-match). This is a config
edit, **not** an architecture change. It is the **only** correlation work with any plausible (still tiny) upside.

### What we do NOT do

- Do **NOT** free ρ per match (ADR-0008 — under-identified).
- Do **NOT** build a copula inversion for the primary path (re-opens the identifiability wall; risks an unstable,
  over-parameterized grid that is harder to validate than the well-posed 2-DoF solve).
- Do **NOT** tighten `reproduce_tol` (3.5e-2 on 1X2) / `reproduce_tol_totals` (4e-2) by adding model complexity —
  chasing the draw residual risks degrading **toto-critical 1X2 fidelity** (toto = 30·r, larger expected mass
  than exact).

The swappable point, if it were ever needed, is `match_model.invert.grid_from_devig` / `build_market_grid`;
nothing downstream changes because `scorito_scorelines.ev` consumes any `ScoreGrid.matrix`.

---

## Consequences

- We keep the **well-posed 2-DoF inversion** and the current relaxed tolerances; **no architecture change, no
  identifiability risk, no opportunity cost** spent on a near-zero-edge refinement.
- The decision is **measured**, not asserted: richer correlation does not change a single argmax scoreline pick
  and gains < 0.1 pt/match across the lowest-separation 90%-of-EV categories — sub-~1.2 points across 12 group
  picks, against entries that routinely differ by hundreds.
- The fixed-ρ ~3% draw error is correctly understood as a **cosmetic reproduce-check artifact**, not an EV leak,
  so we do not over-engineer to "fix" it.
- We retain a **cheap confirming diagnostic** (the exact-score calibration leg) that piggybacks on the
  `vs_market_rps` wiring we need for other reasons anyway, and an optional **config-level** re-estimate of the
  global ρ.
- Low correctness risk: leaving the EV path alone is the conservative choice.

## Alternatives considered

- **Copula inversion in the primary path.** Rejected — re-opens ADR-0008 (3 constraints can't fit λ, μ + free
  dependence); unstable, over-parameterized, harder to validate.
- **Per-match free ρ.** Rejected — ADR-0008; the experiment shows it buys an identical argmax anyway.
- **Bivariate-Poisson / NegBin / ZIP swap for the primary grid.** Rejected for the same identifiability reason;
  these are history-fit predictors, valid only in the marketless fallback or for the global-constant fit.
- **Bump `max_goals` to chase truncation.** Rejected — `max_goals=10` already captures ~1.0 of the mass.
- **Tighten the reproduce tolerance with a richer model.** Rejected — risks degrading toto-critical 1X2 fidelity
  for a cosmetic draw residual.
- **Do nothing at all (no diagnostic).** Acceptable; the diagnostic is opt-in and only worth doing because
  `vs_market_rps` is being wired regardless.

## Open questions

- Should the global ρ (currently ~−0.13 from a DC history fit) be re-estimated from a `WeibullCopula` or NegBin
  fit on the same martj42 history, to see if a better-calibrated single global dependence parameter shifts it?
  Cheap (one fit, one config value), respects ADR-0008 — the only correlation work with plausible (tiny) upside.
- Empirical: on real WC2022 closing odds, does fixed-ρ exact-score Brier actually trail any copula by enough to
  flip > 5% of argmax picks? The synthetic experiment says no; confirm once the historical-odds guard is relaxed
  and `vs_market_rps` is wired.
- Does the toto (30·r) EV have **any** correlation sensitivity? It shouldn't (pure function of 1X2, already
  pinned) — worth a one-line assertion in the calibration backtest.
- **KO-phase only:** after-extra-time scoring + draws-go-to-penalties may change the effective draw structure for
  KO grids; if anything justifies a second look at correlation it is the **KO exact-score distribution**, not
  group.

## Recommendation

**DROP for the EV path (priority: low).** Quantified: richer correlation does **not change a single argmax
scoreline pick** and gains < 0.1 pt/match in the lowest-separation 90%-of-EV categories — **no win-prob impact,
zero efficient-market edge.** The fixed-ρ ~3% draw error is a cosmetic reproduce-check artifact; keep the current
relaxed tolerance and ADR-0008 as-is. **One** small post-Thursday follow-up worth keeping: when WP7
`vs_market_rps` is wired anyway, add an exact-score calibration leg as a confirming diagnostic and optionally
re-estimate the **single global** ρ / dependence constant from a copula fit (a config value, not an architecture
change). **Do not build a copula inversion.**

## Key references

- `packages/match_model/src/scorito_match_model/invert.py` — `tau()`, `dixon_coles_matrix`,
  `invert_to_lambdas`, `grid_from_devig`: the fixed-ρ inversion (equal-weighted 4-residual solve; the comment at
  ~lines 97–103 already names the ~0.03 draw residual as irreducible).
- `packages/match_model/src/scorito_match_model/config.py:33-34` — `reproduce_tol=3.5e-2` (1X2),
  `reproduce_tol_totals=4e-2`: the relaxation that absorbs the draw error.
- `packages/scorelines/src/scorito_scorelines/ev.py` — `expected_points_for_pick` sums the full grid; the EV
  argmax surface whose output is invariant to the correlation change.
- `packages/scorelines/src/scorito_scorelines/standings_coupling.py` — `standings_ev` / `couple_group`: depend on
  the realized table = margins, which the market pins.
- [ADR-0008](ADR-0008-fixed-global-rho.md) — locked: 3 constraints identify (λ, μ) + 1 shape; free ρ per match is
  under-identified / overfits.
- penaltyblog `.venv`: `models/weibull_copula.py`, `models/bivariate_poisson.py`, `models/negative_binomial.py` —
  the richer alternatives; history-fit predictors, not market-inverters.
- `packages/backtest/src/scorito_backtest/{metrics.py,datasets.py}` — RPS/reliability + the not-yet-wired
  `vs_market_rps` where an exact-score calibration leg would live.
