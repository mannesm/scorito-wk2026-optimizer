# ADR-0016 — In-tournament Bayesian updating of team ratings (fallback-lane only)

**Status:** Proposed

**Date:** 2026-06-09

**Relates to:** [ADR-0003](ADR-0003-market-anchored-primary.md) (market-anchored λ/μ primary; history is a
fallback), [ADR-0008](ADR-0008-fixed-global-rho.md) (fixed global ρ), [ADR-0012](ADR-0012-global-joint-simulation-optimizer.md)
(the rich-universe / contrarian engine that consumes `TeamStrength`). All choices below are **provisional**.

---

## Context

As the World Cup plays out, we observe group-stage (and then live knockout) results. The natural instinct is
to **update our team ratings** between rounds — a state-space / dynamic Dixon-Coles / Glicko-style refit — so
that knockout predictions sharpen on what we just saw. This is a real and well-studied technique (Rue &
Salvesen 2000; Crowder et al. 2002; Elvidge 2025; Groll/Ley hybrid Elo). The question for *this* repo is not
"can we build it" (we can, cheaply) but "**does it add win-probability** given the market-primary mandate".

### The one fact that bounds the whole direction

ADR-0003 makes **de-vigged live market odds the source of truth** for per-match (λ, μ). At **every knockout
deadline we re-pull KO odds** (the existing `scorito refresh --phase` flow) and re-de-vig them. **The post-group
KO market already prices the group results.** So "re-de-vig the fresh KO market" *is* the near-optimal
in-tournament update — it incorporates the group results faster and better than three of our own group games can.
Our home-grown Bayesian update is therefore **mostly redundant with the market re-pull** wherever a market exists.

The dynamic-Elo literature (Groll/Ley) puts the **total** in-tournament probability movement at **up to ~5pp**,
but the market captures nearly all of it. Our *marginal* signal — the bit the re-pulled market does **not**
already contain — is small and lives in exactly three narrow lanes:

1. **Marketless / thinly-quoted KO props** — anytime-scorer and goal-defender for fringe players the book does
   not quote. Real, uncompeted edge. **This is the only defensible pocket.** But topscorer is only ~208 of our
   EV and is dominated by the 4:2:1 position multiplier (R8), not by E[goals] precision.
2. **A book over/under-reaction thesis** — *if* the post-group KO market systematically over/under-reacts to
   group results we could exploit it. The literature says books are roughly efficient here; **thin and unproven**
   until we measure it.
3. **Internal forecasting BEFORE KO odds post** — a sharper in-house number for timing / sanity-checking the
   market re-pull. Useful operationally; does **not** change a submitted pick.

### What the update cannot touch at all

~90% of our EV sits in **match + standings**, both **group-phase categories that are LOCKED before any group
result exists** — the update is structurally incapable of moving them. The **champion bonus (250) is LOCKED at
the group deadline** per the verified rules; the update cannot change it mid-tournament either, and the KO
outright market is sharp regardless. So the realistic win-prob lift is concentrated on the smallest,
most-multiplier-dominated category (topscorer ~208) plus operational forecasting.

### Why the fit to our stack is nonetheless high

The update's **output type is already our currency.** It produces a `dict[martj42_name -> TeamStrength]` — the
exact input the tournament MC and the strengths-derived topscorer path already consume. `TeamStrength{attack,
defence, sigma}` (with `TeamStrength.from_rating(rating)`) is constructed today in
`scorito_orchestration.strengths.team_strengths_from_grids`. A KO-phase updater is a **drop-in augmentation of
that function**: same signature `(...) -> dict[str, TeamStrength]`, keyed by martj42_name, so the tournament MC
swaps inputs with zero downstream change. `Phase.round_index` is available for per-round KO weighting.

Two interchangeable backends both already live in our deps:

| Backend | Mechanism | New dep? | Cost |
|---|---|---|---|
| (a) **penaltyblog point-in-time refit** | Append the played WC results to the martj42 frame; refit `DixonColesGoalModel` with `as_of=<KO deadline>` and `pb.models.dixon_coles_weights(..., base_date=as_of)` time-decay so recent games dominate via ξ-decay; read `get_params()` attack/defence → `TeamStrength`. We already own ~90% of this in `match_model/history.py`. | No | Trivial (≤5 refits, offline, deterministic) |
| (b) **Glicko / OU-Kalman on the scalar rating** | ~40 lines on top of `TeamStrength.from_rating`: state `s_{t+1}=ρ·s_t+(1−ρ)·μ+ε`, Extended-Kalman gain scaling the update by surprise × uncertainty (Elvidge 2025). `pb.ratings.Elo`/`PiRatingSystem` exist if we prefer a library. | No | Trivial |

The penaltyblog refit is slow-ish (noted in `history.py`), but we refit **at most 5 times** (once per KO round),
offline and deterministic, so the cost is irrelevant.

### The two real risks

- **ADR-0003 violation by stealth.** If the update ever gets **blended into market grids** it silently competes
  with the bookmaker we explicitly decided not to beat. It must stay strictly in the **fallback lane**
  (marketless + pre-odds forecasting), gated like `history.py`.
- **Overfitting 3 games.** At World-Cup Elo K≈60 sensitivity, three group results (e.g. a 3–0 dead-rubber win)
  can swing a rating hard on noise; a naive update can be **worse than the prior**. Mitigations below.

Plus a **data-freshness** risk: the 48 group results must be in our martj42 frame **before the R32 deadline**,
or the updater runs on a stale frame.

---

## Decision

Build an in-tournament Bayesian updater as a **deferred, post-Thursday, knockout-phase** component, scoped to
the **fallback lane and marketless props only**. It **never** blends into market grids by default and **never**
touches a LOCKED category (group match/standings, champion bonus).

### 1. Updater entry point (drop-in, same signature as today)

```
scorito_orchestration.strengths.ko_team_strengths(
    fixtures, prior_strengths, results_to_date, as_of
) -> dict[str, TeamStrength]        # keyed by martj42_name, identical contract to team_strengths_from_grids
```

Two interchangeable backends behind it (penaltyblog refit = the cheapest path; Glicko/Kalman = the
no-extra-machinery alternative), selected by config. The tournament MC swaps inputs with **zero** downstream
change.

### 2. When it runs

At each **KO deadline**, offline, after `scorito refresh --phase <KO>` has re-pulled the KO market. The market
re-pull stays **primary** (ADR-0003); the updater runs in parallel and feeds **only** the fallback lane. ≤5
invocations total (R32, R16, QF, SF, F).

### 3. How it feeds `TeamStrength`

- **penaltyblog backend:** append the played WC results (48 group + KO-to-date) to the martj42 frame; refit with
  `dixon_coles_weights(..., base_date=as_of)`; map `get_params()` attack/defence → `TeamStrength`.
- **Glicko/Kalman backend:** update the scalar supremacy rating from the new results; `TeamStrength.from_rating`.

The updated strengths flow into `MonteCarloTournament.from_config(...).forecast(strengths, …)` exactly as today
(champion / `p_reach` refresh). This also refreshes the `advancement_weights` that
`topscorers.expected_goals.expected_matches_in_phase` consumes for KO E[matches].

### 4. How it feeds topscorer E[goals] — the only value pocket

Route the group-updated per-player rate into the **existing** topscorer fallback prior
(`topscorers.expected_goals.per_match_goal_rate(..., fallback_prior=...)`, the `fbref_xg` lane). It feeds the
**fallback prior, never overriding a matched market quote.** Group-stage minutes/xG (soccerdata/Understat for
national-team xG; FBref is club-only) sharpen per-player E[goals] where the book has not quoted. This is the
highest-value, lowest-competition target for the update.

### 5. Strategy / objective — no change

No objective change. Updated strengths flow through the same
`StrategyService.build_entry(..., objective, field_sim, …)`. If/when WP9's rich-universe field sim (ADR-0012)
lands, the updated strengths are simply what the universe sampler draws from.

### 6. Gate — must beat the re-de-vigged market before it can override anything

Extend `scorito_backtest`'s `vs_market_rps` (this requires **relaxing the `OddsBudgetExceededError` historical
guard** in `data/odds.py` ~line 180, now the $30/20k paid tier exists). On held-out WC2022 / Euro KO matches,
compare KO-match RPS of (re-de-vigged market) vs (our group-updated model). The updater is **permitted to
override a market value only if it passes this gate** — otherwise it stays a marketless-only tool.

### 7. Overfit mitigations

Cap per-team update magnitude / inflate observation noise so three group games (esp. dead-rubber blowouts) do
not overpower the prior; keep global ρ **fixed** (ADR-0008); fit the update magnitude on the backtest or fix it
conservatively; small-sample WC teams may still need the `history.py` min-history floor — test which.

---

## Consequences

- We get a clean, cheap in-tournament updater whose output is already the tournament MC's input type, with **no
  EV-path or Thursday-deadline disturbance** (match/standings/champion are group-locked).
- **Honesty is structural:** the updater lives in the fallback lane and is gated by a vs-market RPS backtest, so
  it can never silently compete with the book (ADR-0003) and can never override a market value it has not been
  shown to beat.
- The realized lift is **low-to-medium and narrow**: marketless KO topscorer / goal-defender priors (a real but
  bounded gain on a ~208-EV, multiplier-dominated category) plus a sharper pre-odds internal forecast. **Do not
  expect this to move national-pool P(rank) measurably.**
- Cost: one refit per KO round (offline, deterministic, trivial), plus the one-time work of relaxing the
  historical-odds guard and wiring `vs_market_rps` (needed for other reasons anyway).
- Risks accepted and bounded: ADR-0003-violation-by-stealth (mitigated by fallback-lane gating) and
  overfit-3-games (mitigated by update-magnitude caps + the backtest gate). Data-freshness must be ensured
  before the R32 deadline (small direct results fetch via the deferred API-Football free tier if the public CSV
  lags).

## Alternatives considered

- **Blend the update into market grids.** Rejected — direct ADR-0003 violation; silently bets against the book
  we chose not to beat.
- **No in-tournament update at all (re-pull market only).** The honest baseline and the right default for
  market-quoted KO matches. We adopt it as primary; the updater only *adds* a fallback-lane signal where no
  market exists.
- **Free ρ per match during the update / per-match dynamic ρ.** Rejected — under-identified (ADR-0008); the
  update changes attack/defence, not ρ.
- **Heavy hierarchical Bayesian state-space (full Rue & Salvesen MCMC) at each round.** Rejected for now —
  effort/complexity out of proportion to a low win-prob ceiling; the penaltyblog point-in-time refit or the
  ~40-line Glicko/Kalman achieve the same fallback-lane purpose.

## Open questions

- Does the post-group KO market actually over/under-react to group results in an exploitable way? Needs the
  historical-odds guard relaxed + a `vs_market_rps` study on WC2022/Euro KO matches before we trust any override.
- **Data freshness:** will the 48 group results be in our martj42 frame before the R32 deadline, or do we need a
  small direct results fetch (API-Football free) to avoid refitting on a stale frame?
- penaltyblog refit vs lightweight Glicko/Kalman: which gives better point-in-time KO RPS on the backtest, and
  is the attack/defence → `TeamStrength` mapping stable enough for small-sample WC teams (do we still need the
  `history.py` min-history floor)?
- How to set the update magnitude / observation noise so three group games (esp. dead-rubber blowouts) do not
  overpower the prior — fit by the backtest, or fix conservatively?
- Does Scorito re-pull/relock anything at KO deadlines beyond new topscorer picks (4/round) and KO scorelines?
  Confirms exactly which categories the update can touch (champion bonus and group standings are locked).
- If WP9's rich-universe field sim lands, does feeding it group-updated strengths change the contrarian tilt
  enough to matter, or is the field's update swamped by the same market re-pull?

## Recommendation

**Defer (post-Thursday, knockout-phase). Priority: LOW-to-MEDIUM**, below WP9's contrarian engine (ADR-0012) and
below relaxing the historical-odds guard + wiring `vs_market_rps`. Build it narrowly: a fallback-lane
in-tournament updater (penaltyblog point-in-time refit is the cheapest path since `history.py` already does ~90%
of it) feeding **marketless KO topscorer priors** and the internal pre-odds forecast — **not** blended into
market grids, gated by a `vs_market_rps` backtest that proves it beats the re-de-vigged KO market before it is
ever allowed to override a market value. **Do NOT let it touch the Thursday group entry** (match / standings /
champion are group-locked).

## Key references

- Crowder, Dixon, Ledford, Robinson (2002), *Dynamic modelling and prediction of English Football League matches
  for betting* — Dixon-Coles as a non-Gaussian state-space model with time-varying attack/defence.
- Rue & Salvesen (2000), *Prediction and retrospective analysis of soccer matches in a league* — dynamic GLM
  within Dixon-Coles; the canonical Bayesian time-varying-strength reference.
- Elvidge (2025), *Tracking Football Team Strengths with a Bayesian Kalman Model* — OU-process state
  `s_{t+1}=ρ·s_t+(1−ρ)·μ+ε` with Extended-Kalman gain scaling updates by surprise × uncertainty.
  <https://seanelvidge.com/articles/2025/Football_team_rankings/>
- *Bayesian weighted discrete-time dynamic models for association football prediction* (2025) — spike-and-slab
  commensurate priors; biggest gains in short-horizon prediction. <https://arxiv.org/html/2508.05891v1>
- Groll, Ley, Schauberger, Van Eetvelde — hybrid Elo + ML World Cup forecasting; dynamic in-tournament Elo
  updating moves probabilities up to ~5pp. <https://epub.ub.uni-muenchen.de/31579/1/Groll_Prediction.pdf>
- World Football Elo Ratings (K=60 for World Cup finals; goal-margin K bump) — sensitivity scale of a single
  tournament result. <https://en.wikipedia.org/wiki/World_Football_Elo_Ratings>
- *Simplified Kalman filter for online rating: one-fits-all* (arXiv 2104.14012) — generic approximate-Kalman
  online rating usable with any skill-outcome model. <https://ar5iv.labs.arxiv.org/html/2104.14012>
