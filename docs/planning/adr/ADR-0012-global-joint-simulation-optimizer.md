# ADR-0012 — Global joint simulation optimizer (the contrarian engine)

**Status:** Proposed

**Date:** 2026-06-09

**Supersedes/extends:** [ADR-0009](ADR-0009-swappable-objective.md) (swappable objective). This ADR makes the
`expected_rank` / `p_win` objectives *real* (today they degrade to `ev_points` because no field sim exists) by
specifying the engine they need: a global, simulation-based optimizer over the joint tournament distribution.

---

## Context

The current entry is built **component-wise**: scorelines (WP3, EV-argmax per match + within-group standings
coupling), topscorers (WP4, EV per player), champion (WP5/market). Each maximizes its own expected points under
`ScoringRules`. The user has two competitions with **different objectives**: a small friends' subleague where
maximizing expected points (EV) is right, and the ~1M national *klassement* where the goal is to **win / finish
high**, which is a different optimization. The swappable-objective hook (ADR-0009) exists, but the contrarian
side is inert.

### The central mathematical fact (why "global joint optimization" is mostly mis-stated)

Scorito's total score for an entry `e` on a realized tournament `ω` is **additive**:

```
S(e, ω) = Σ_m match_points(scoreline_e[m], ω[m])          # 72 group matches (45·r exact / 30·r toto, take-higher)
        + Σ_g standings_points(table_e[g], ω.table[g])     # 25·pos, ≤100/group — table_e[g] is DETERMINED by the 6 scorelines in g
        + Σ_p topscorer_points(player_e[p], ω.goals)       # 4:2:1 · per-goal · #goals
        + champion_points(champ_e, ω.champion)             # 250 if correct
```

Expectation is **linear**, so for the **EV objective** `J_EV(e) = E_ω[S(e,ω)]`:

```
argmax_e E[S(e,ω)] = ( argmax per match,  argmax standings-coupled per group,  argmax per topscorer,  argmax champion )
```

i.e. the global EV-argmax **decomposes into exactly the per-component argmax we already ship**. The *only* term
that is not separable across decision variables is **group standings**, because `table_e[g]` depends jointly on a
group's 6 scoreline picks — and that joint term is **already handled** within-group by `scorelines.couple_group()`
(coordinate ascent over the 6 picks maximizing `Σ match EV + standings_ev`). The cross-category coupling people
*imagine* matters for EV (a strong team tops its group **and** is your champion **and** supplies your topscorer)
does **not** change the EV-argmax: `E[A+B+C]` is maximized by maximizing each of `E[A], E[B], E[C]` separately,
regardless of how correlated `A, B, C` are.

**Conclusion:** a "global joint optimizer over the simulated distribution" buys **≈ 0** for `E[points]` beyond
what the current pipeline + within-group standings coupling already achieve. Anyone proposing it *for EV* is
optimizing model elegance, not points.

### Where joint optimization genuinely changes the answer

The decomposition above relies on `J` being a **linear functional of the score distribution**. The win-oriented
objectives are **non-linear** functionals of `S(e,ω)`, and they depend on the **field** (the other entrants):

```
J_pwin(e)  = P_ω( S(e,ω) > max_j S(f_j, ω) )            # finish strictly above every field entry f_j
J_prize(e) = E_ω[ prize( rank of S(e,ω) among the field ) ]   # expected prize under the tiered/tie-split table
```

For these, **the whole joint distribution of `S(e,ω)` matters**, not just its mean:

1. **Variance / tail shaping.** Winning a 1M pool requires an upper-tail outcome. Correlated bets that move
   together (champion = the team that also tops your group and scores your topscorer) *increase the variance* of
   your total in the worlds where you're right — exactly what a contrarian, win-seeking entry wants, and exactly
   what EV-argmax ignores. Anti-correlated/hedged bets reduce variance (good for protecting a lead in a tiny
   subleague, bad for winning a huge one).
2. **The field.** `P(rank=1)` is defined *relative to opponents*. Moving a pick off the chalk only helps if the
   field is on the chalk there. This needs an **ownership/field model** (see ADR-0013) and is meaningless under EV.
3. **Genuine joint structure** that EV-argmax already captures but the win-objective re-weights: one realized
   match `ω[m]` simultaneously feeds the scoreline pick **and** the group table **and** (via goals) topscorers.
   Under EV these are summed independently; under `P(rank=1)` their *co-movement* is the lever.

So the architecturally important object is **not** a cleverer EV optimizer — it is a **simulation-based,
field-aware optimizer of a non-linear functional**, with EV as the trivial special case. "Global joint
optimization" and "the contrarian engine" are the same package. We name it **WP9 / `scorito_jointopt`**.

---

## Decision

Build a **global joint simulation optimizer** as a new package `scorito_jointopt` (WP9) with four layers, each
independently testable, that plugs into the existing `Objective` hook (ADR-0009) via `ObjectiveContext.field_sim`.
**No EV path changes**; the Thursday entry is unaffected (the optimizer is opt-in behind `objective="p_win"` /
`"expected_rank"` with a field model supplied).

### 1. Rich CRN universe tensor (extend WP5)

`scorito_tournament.simulate_one` already plays every group scoreline and the full KO tree from a single
per-sim strength draw (Common Random Numbers via `SeedSequence(seed).spawn`), but **discards** the per-match
scorelines and per-player goals — `SimUniverse` keeps only `{champion, reached, group_rank}`.

Extend it (additively, behind a flag so the existing forecast path is untouched) to emit a **`RichUniverse`**:

```
RichUniverse:
  champion: str
  reached: dict[team, Phase]
  group_rank: dict[team, int]
  group_tables: dict[group, tuple[team, ...]]        # realized finishing order per group (for standings scoring)
  match_scores: dict[match_key, tuple[int, int]]     # realized (home,away) goals for all 72 group matches (+ KO if needed)
  team_goals: dict[team, int]                         # goals per team per universe (topscorer attribution input)
```

Player-level goals: WC topscorer scoring needs **per-player** goals, but the tournament sim is team-level. We
attribute a team's sampled goals to players via a **per-player share** `s_p` (from the WP4 anytime-scorer model:
`s_p ∝ E[goals_p]`, normalized within team), drawn with the **same CRN stream** so universes stay paired. This is
an explicit modeling choice (documented), not ground truth — penalty/set-piece flags from the crosswalk refine
`s_p`. Marketless players fall back to position-prior shares.

The tensor is the **WP5↔WP6 CRN handoff contract** flagged OPEN in the WP6 spec. Shape decision: store as
struct-of-arrays (numpy) keyed by sim index so `N` universes × (72 matches + 48 teams) fits in memory for
`N≈20k` and any candidate entry can be scored over the **identical** sampled universes (true CRN, low-variance
paired comparison of entries).

### 2. Universe entry scorer

A pure function `score_entry_on_universe(entry, universe, rules) -> float` that computes `S(e,ω)` for one
`RichUniverse`, reusing the **verified** rule functions (`ScoringRules.points_for_match`, the standings
tiebreaker chain via `scorelines.predicted_table` against `universe.group_tables`, the 4:2:1 topscorer math, the
champion bonus). Vectorized over the `N`-universe tensor it yields a **score vector** `S_e ∈ ℝ^N` — the empirical
distribution of our total. This is the single source of truth for *every* objective (EV = `mean(S_e)`).

### 3. Field model (the opponents) — see ADR-0013

A `FieldModel.sample(n_opponents, draw, grids, ownership) -> list[EntryCandidate]` producing synthetic opponent
entries from **measured-where-possible, qualitative-otherwise** ownership (the field over-picks the favourite
champion, draws, and inflated decisive scores). Each opponent is scored on the **same** `RichUniverse` tensor →
a field score matrix `F ∈ ℝ^{n_opp × N}`. The field is the only thing that makes `P(rank=1)` well-defined; with
no field it is undefined and the objective must refuse (not silently fall back to EV without saying so).

### 4. Swappable functional + local search

```
J(e) over the universe sample, selectable:
  ev        : mean_k S_e[k]
  p_win     : mean_k 1[ S_e[k] > max_j F[j,k] ]                    # CRN-paired: same k for us and field
  e_prize   : mean_k prize( rank of S_e[k] within {S_e[k]} ∪ F[:,k] )   # tiered table + tie-split (ADR-0013)
```

Optimizer: **coordinate ascent / local search** over the decision variables (per-match scoreline from its top-k
EV candidates, topscorer swaps, champion swaps), accepting a move iff `J` improves on the **CRN-shared** universe
sample — the same pattern as `couple_group`, generalized from `Σ match EV + standings_ev` to an arbitrary `J`.
Start from the EV entry (a strong warm start) so `p_win`/`e_prize` only deviate where the field + tail justify it.
CRN (paired universes across candidate moves) is what makes the noisy `1[...]` objective optimizable at feasible
`N`; report the Monte-Carlo SE of `J` so we never chase noise.

### Integration path (against today's code)

- `scorito_tournament`: add `RichUniverse` + a `simulate_rich(...)` / `forecast(..., rich=True)` that yields the
  tensor. Existing `SimUniverse`/`forecast` untouched (additive).
- `scorito_jointopt` (new): `universe_scorer.py`, `field.py` (impl of ADR-0013), `objective_fn.py` (the `J`
  functionals + prize table), `optimize.py` (local search), `service.py` (`JointOptimizer.optimize(entry0, …) ->
  (entry, FieldSimReport)`), `interface.py`, `config.py`, `types.py`, `errors.py`.
- `scorito_strategy`: **no signature change.** `JointOptimizer` returns a `FieldSimReport` carrying `p_win`,
  `expected_rank`, `expected_prize`, leverage diagnostics; `StrategyService.build_entry(..., field_sim=report)`
  already routes it to `ObjectiveContext.field_sim`, and `ExpectedRankObjective`/`PWinObjective` already read
  `p_win` off it. The contrarian re-ranking happens in `jointopt` *before* assembly; strategy just stamps it.
- `scorito_backtest`: the field-sim `P(win)` is **directional, never validated** (R6: one tournament = one
  sample). The backtest validates per-match RPS + the universe scorer's rule correctness on past tournaments
  (`rule_scoring`), **not** pool rank. The optimizer must print this disclaimer in `FieldSimReport`.

---

## Consequences

- The `expected_rank` / `p_win` objectives become real, driven by a defensible (if fragile) field model, **without
  touching the EV path or the Thursday deadline**. The same engine serves both competitions: pick `ev`/`e_prize`
  with mild leverage for the national pool, `p_win` with aggressive leverage for the tiny subleague (gated by a
  `pool_profile`).
- **Honesty is enforced structurally:** EV gains from "going joint" are ~0 (proven above) and we say so; all the
  value is contrarian and rests on the *unmeasured* field, so every contrarian number ships with its Monte-Carlo
  SE and an R6 disclaimer. We do not over-claim a measured win probability.
- Cost: a real second engine (sim tensor memory, optimizer runtime). Bounded by `N` and top-k candidate width;
  warm-started from EV so it converges fast. Post-submission / knockout work, not deadline-critical.
- The single-entry constraint matters: if Scorito allows **only one team per user**, the optimizer's objective is
  a single global choice and `e_prize`-with-mild-leverage is the sane default; if it allows **multiple teams**,
  we run the optimizer twice (EV entry for the subleague, contrarian entry for the national pool) and the conflict
  dissolves. Resolve this in ADR-0013 (it changes how the optimizer is *invoked*, not its design).

## Alternatives considered

- **A cleverer EV optimizer (ILP/joint argmax over all picks).** Rejected: provably no EV gain over
  component-wise + within-group standings coupling (linearity of expectation). Pure complexity.
- **Closed-form `P(rank=1)`.** Rejected: the score distribution is non-Gaussian, heavy-tailed, and field-relative;
  there is no tractable closed form. Simulation with CRN is the standard (Clair & Letscher 2007; Hunter, Vielma &
  Zaman, "Picking Winners").
- **Re-rank only the champion under the field (no scoreline/topscorer tilt).** A valid *MVP* of this ADR (the
  champion is the single highest-leverage locked, high-bonus contrarian knob) and the recommended first slice —
  but the full engine generalizes it to all decision variables once the substrate exists.
- **Skip it; ship EV everywhere.** Leaves national-pool win-equity on the table — the user's explicit second
  objective. Rejected.

## Open questions (resolved in WP9 spec / ADR-0013)

- Player-goal attribution `s_p`: anytime-scorer share vs a richer multinomial; how much penalty/set-piece flags move it.
- Prize table + tie-split structure (Scorito's real tiers are unknown — parametrize, document).
- `N` and optimizer width for a stable `J` SE at acceptable runtime.
- Single-team vs multi-team Scorito policy (changes invocation, not design).
