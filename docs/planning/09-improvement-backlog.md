# 09 — Consolidated Improvement Backlog

> **Status: all items PROVISIONAL.** Ranked by **win-probability impact**, not by raw EV or elegance.
> This doc consolidates seven research directions (global joint sim, ownership/field model, squad strength,
> market construction, in-tournament Bayesian updating, correlation structure, and the efficient-market ceiling)
> into one prioritized backlog. It is the planning companion to [ADR-0012](adr/ADR-0012-global-joint-simulation-optimizer.md)
> (the joint-sim/contrarian engine, WP9) and extends [ADR-0009](adr/ADR-0009-swappable-objective.md).
>
> **Hard constraint (repeated everywhere below):** nothing here may disturb the deadline-critical FOREGROUND —
> the player crosswalk + penalty/set-piece flags, champion calibration, and **submitting the group entry before
> Thu 2026-06-11 21:00 CEST**. Everything in this backlog is **POST-submission** (knockout phase or national-pool
> edge), with the sole exception of the already-planned foreground tasks, which are listed for completeness only.

---

## 0. The one-paragraph honest summary

We are **market-anchored** ([ADR-0003](adr/ADR-0003-market-anchored-primary.md)) and we explicitly do **not**
try to beat the bookmaker on goals — and we shouldn't, because the goal market is efficient (1X2 closing-line
RPS clusters at ~0.18–0.20 across leagues and tiers; WC matches are the *most* liquid football markets). The
EV path is essentially solved: by linearity of expectation the additive `expected_total_points` argmax
**decomposes** into the per-component argmaxes we already ship (`scorito_scorelines`, `scorito_topscorers`,
champion, with within-group standings already coupled by `couple_group()`), so a "global joint optimizer" adds
**~0 to EV** (proven in [ADR-0012](adr/ADR-0012-global-joint-simulation-optimizer.md)). The *only* remaining
edge lives in the **DECISION layer against the FIELD** — the non-linear `P(rank=1)`/expected-prize functional —
and that edge is **large in the small friends subleague** and **small-but-real in the ~1M national pool**, where
~90% of expected points (match 1424 + standings 721 of ~2386) sit in the two **lowest-separation** categories
where everyone scores alike. The single highest-leverage levers are therefore (1) the **WP9 joint-sim
substrate + field/ownership model** and (2) wiring **`vs_market_rps`** so the gate has a market baseline and the
contrarian deviations are *licensed* by a sharper-than-field reference. Everything else — squad strength, market
construction, Bayesian updating, richer correlation — is intellectually interesting and low-leverage.

---

## 1. Prioritized research backlog

Columns: **item · improves (Thursday-entry | knockout/national-later) · win-prob impact (H/M/L) · effort
(S/M/L/XL) · risk · data needed · recommendation.** Within each section, ordered top-to-bottom by win-prob
leverage.

### 1a. PRE-THURSDAY — do NOT disturb the foreground

> There is **nothing new** to build here. The Thursday entry ships on the already-planned foreground only.
> Every research direction below decomposes to **~0 EV** for the group entry (proven by linearity, ADR-0012),
> and the group categories (match, standings, champion bonus) are **locked at the group deadline** — so no
> post-research item can even touch them. Listed for completeness so the table is honest about what Thursday
> actually depends on.

| item | improves | win-prob | effort | risk | data needed | recommendation |
|---|---|---|---|---|---|---|
| **Player crosswalk + penalty/set-piece flags** (already planned, R8) | Thursday-entry | — (correctness, not edge) | (in plan) | mis-map flips topscorer EV 4× (R8) | Wikipedia squad positions + anytime-scorer odds (already wired) | **DO — already the foreground.** Spot-check top ~30; require an `E[goals]` floor; favour confirmed takers. |
| **Champion calibration** (already planned) | Thursday-entry | — (locked bonus) | (in plan) | bad calibration wastes the 250 locked bonus | de-vigged outright/champion market (already wired) | **DO — already the foreground.** |
| **Submit before 21:00 CEST Thu** (already planned) | Thursday-entry | — (table stakes) | (in plan) | TZ off-by-one → late/void entry | fixtures + deadline; `assert deadline > now` | **DO — already the foreground.** |
| Everything in §1b below | — | (see §1b) | — | — | — | **DEFER — all of it is post-submission.** Touching any of it before Thursday is pure risk for ~0 EV. |

### 1b. POST-SUBMISSION — knockout phase and national-pool edge

| # | item | improves | win-prob | effort | risk | data needed | recommendation |
|---|---|---|---|---|---|---|---|
| **P1** | **`vs_market_rps` gate** — relax the historical-odds hard-block (`OddsBudgetExceededError`), fetch WC2022/Euro closing odds, de-vig, score market RPS as the baseline our Dixon-Coles must clear | knockout/national-later (defensive) | **L** (defensive, not a points lever) | **M** | over-burning 10× historical credits; reading delayed odds as the close | The Odds API **historical** endpoint (paid 20k tier, 10×): WC2022 ~1–2k cr, +Euros ~3–5k cr — inside budget | **BUILD FIRST.** Cheap, defensive; without it we could ship a miscalibrated model and the contrarian engine has no field reference. Prereq for trusting any later override. |
| **P2** | **WP9 rich-universe substrate + universe scorer + EV-recovery regression** — `simulate_rich(...) -> RichUniverse` exposing per-match scorelines, per-player goal draws, realized tables (currently computed-then-DISCARDED inside `simulate_one`); a `score_entry_in_universe(entry, u, rules)` scorer; assert `J=E[score]` reproduces the additive optimum | knockout/national-later | **M** (subleague H, national M) | **XL** | none for the substrate itself; the per-player goal sampler is the new modeling piece | **internal only** ($0): reuses `ScoreGrid`, `TeamStrength`, `GroupStandingProbs`, topscorer `E[goals]`; CRN via existing `SeedSequence(seed).spawn` | **BUILD SECOND.** Low-risk, reusable, empirically *validates the decomposition*. The substrate every contrarian/field lever depends on. |
| **P3** | **Field / ownership model** — opaque `FieldSimResult` with `.p_win`, passed via `StrategyService.build_entry(field_sim=...)` → `ObjectiveContext.field_sim`; cheap market-derived **focal-inflation prior** first (no scraping), Pouletips scraper only if A/B proves lift | knockout/national-later | **M** (subleague H, national L–M) | **M** | UNMEASURABLE field (no Scorito ownership) → directional only, un-backtestable (R6); ToS on scraped sites | market grid (already paid) for the focal prior; optional Pouletips HTML scrape ($0, ToS-flagged); optional cheap OpenRouter parse (<$0.05) | **BUILD THIRD, gated.** Highest win-prob lever *for the subleague*; bounded for national. Cap leverage; A/B field-on vs market-prior in backtest. **Gate on the one-entry-per-account question (Q-MULTI).** |
| **P4** | **Squad-strength topscorer prior + marketless fallback** — add `Club` to `squads.py`; use club xG/90 × minutes-share as the `fallback_prior` in `per_match_goal_rate(...)` for marketless/bench players; emit a market-vs-squad **disagreement flag** for the WP9 field-sim. Author **ADR-0013**. | knockout/national-later | **L** (L–M on topscorer only) | **L** | coverage bias (xGChain only 6 leagues; FBref club-only); club-name mis-join (R8 class); FBref scrape ban if re-pulled in the loop | `soccerdata` (FBref+Understat, $0, rate-limited, write-once); StatsBomb open data for historical validation ($0) | **DEFER, then build narrowly.** Only the topscorer-prior + disagreement-flag pieces; do **NOT** blend into market-anchored strength (ADR-0003) until it beats de-vigged closing-odds RPS out-of-sample. |
| **P5** | **Market construction — consensus-of-sharps de-vig** — blend Pinnacle + `betfair_ex_eu` (both already in our `eu` snapshot) inside `devig()`; degrade to Pinnacle-only when Betfair is thin; extend `devig_books_used()` provenance | knockout/national-later | **L** | **M** | rarely flips a modal 1X2 (coarse non-stacking toto is insensitive); overfitting a movement signal on ~128 matches | **$0 incremental** (same `eu` snapshot already cached; cost = markets×regions, book-count-independent) | **DEFER, low priority.** Real value is as the **defensible field reference that licenses WP9 deviations**, not a standalone points gain. Closing-line-movement study = single capped historical experiment, must beat the close OOS. **DROP** the direct Betfair API (£499 / redundant). |
| **P6** | **In-tournament Bayesian updating** — `ko_team_strengths(...) -> dict[str, TeamStrength]` via penaltyblog point-in-time refit (`as_of=`, `dixon_coles_weights`) appending played results; **fallback lane only**, feeds marketless KO topscorer priors + pre-odds internal forecast. ADR-0013. | knockout-later | **L** | **M** | ADR-0003 violation by stealth if blended; overfitting 3 group games (K≈60 swings on a dead-rubber blowout); data freshness before R32 deadline | martj42 results (already ingested, freshness risk) + re-pulled KO odds (the *baseline it must beat*, ~$1–3) | **DEFER, low.** At each KO deadline we re-pull KO odds, which already price the group results — the re-de-vig **is** the near-optimal update. Confine to marketless props; gate on `vs_market_rps`; never touch locked categories. |
| **P7** | **Correlation structure** (Weibull-copula / bivariate-Poisson / per-match ρ) | — (EV path, group-locked) | **L** (~zero) | **M** | re-opens ADR-0008 identifiability; could degrade toto-critical 1X2 fidelity | none new for the experiment; copula global-ρ re-fit on martj42 ($0) | **DROP for the EV path.** Verified in-repo: richer correlation **does not change a single argmax scoreline** and gains <0.1 pt/match in the 90%-of-EV low-separation categories. Keep one cheap follow-up: an exact-score **calibration leg** in `vs_market_rps`, and optionally re-estimate the single **global** ρ as a config value (not an architecture change). Never free ρ per match (ADR-0008). |

---

## 2. The efficient-market ceiling (the honesty deliverable)

**Plain statement: the forecasting ceiling is ~0, and we are buying a slightly-better lottery ticket in the
national pool and a genuinely decisive decision layer in the friends pool.** No hand-waving — here is the
quantified case and exactly which directions move the needle.

### 2a. What the market already gives us (the ceiling on forecasting)

- **1X2 is near-perfectly calibrated.** Best models and the closing line both sit at **RPS ~0.18–0.20**;
  models "rarely beat the market significantly" (penaltyblog's own 250M-line study; Constantinou–Fenton;
  Wheatcroft). Pinnacle closing odds correlate **r²≈0.997** with realized frequencies over ~398k games.
  Beating the **close** (positive CLV) is the accepted definition of skill, and most public/statistical models
  do not achieve it.
- **The thin-market hope is a mirage for internationals.** Illiquid markets defend themselves with *higher
  margin* (overround 4.65% → 12%), not worse calibration (Mongolia RPS 0.192 ≈ top leagues). And WC matches
  are anyway **10–20× the liquidity of a Premier League match**, so the closing line is maximally efficient.
- **The one real imperfection that touches us is not tradeable.** Favourite–longshot bias exists in **exact
  scorelines** but **not in results** (Reade–Singleton–Vaughan Williams 2020) — and it is *not* on-average
  profitably exploitable after margin, *and* The Odds API exposes **no correct-score market**, so we model
  scorelines from 1X2+O/U anyway and the fixed-ρ grid largely washes it out (Direction-6 in-repo experiment).

### 2b. Why the decision layer still has edge (the floor the market can't price)

The market prices **goals**, not **opponents**. Clair & Letscher (2007) prove that in large pools the optimal
pick maximizes *realized-prob / crowd-prob* ("pick the edge"), and that **"picking all favourites is one of the
few losing bets."** This is a win-probability lever the bookmaker *cannot* price away because it is about
beating the **field**, not the book. That is the entire thesis of WP9/ADR-0012.

### 2c. The two structural ceilings on how much that buys us

1. **~90% of expected points are in low-separation categories.** Of ~2386 EV, match 1424 + standings 721 are
   the buckets where the whole field uses the same market-anchored numbers and clusters tightly. Even a perfect
   tail-shaping entry moves *national* rank only modestly, because rank is dominated by near-common-mode points.
   The levers with real separation — champion (33 EV), topscorer (208 EV, multiplier-dominated), a handful of
   contrarian scorelines — are exactly the **small-EV** categories. Contrarianism therefore trades a little EV
   for tail mass that only matters when the field is **small** or prizes are **extremely top-heavy**.
2. **The field model is unmeasured.** Scorito publishes no ownership (confirmed for WK2022/EK2024/WK2026). Every
   accessible "ownership" proxy (Pouletips' Monte-Carlo tables, Scorito's editorial picks, Radio Scorito) is
   itself bookmaker-odds-derived, so it correlates ~1:1 with our own de-vigged grid — **little new probabilistic
   information**. The only genuine signal is **behavioural over-concentration** on focal points (favourite
   champion, draws, 1-0/2-0/3-0 scorelines, the top-1 topscorer), most of which is recoverable from the market
   grid alone via a focal-inflation prior. So the contrarian tilt's **sign** can be right while its **magnitude**
   is guesswork, and it **cannot be backtested** (1 tournament = 1 sample, R6).

### 2d. The verdict — which directions move the needle vs are interesting-but-low-leverage

| Direction | Moves the needle? | Honest one-liner |
|---|---|---|
| **WP9 joint-sim substrate (P2) + field/ownership model (P3)** | **YES** — the only real win-prob lever | Decisive in the small subleague; small-but-real expected-percentile/prize lift in the 1M pool. EV path = exactly 0. |
| **`vs_market_rps` gate (P1)** | **YES — defensively** | Doesn't add points; it's the *licence* to deviate and the guard against shipping a miscalibrated model. |
| Squad strength (P4) | Marginal | Real only as a marketless topscorer prior + disagreement flag; redundant against an efficient WC market for strength. |
| Market construction (P5) | Marginal | A more-robust "true p" that is *no worse* than Pinnacle-alone; value is as WP9's field reference, not points. |
| Bayesian updating (P6) | Marginal | The re-pulled KO market already embeds group results; edge survives only on marketless KO props. |
| Correlation structure (P7) | **NO** | Doesn't change a single argmax pick; the ~3% fixed-ρ draw error is a cosmetic reproduce-check artifact, not an EV leak. |
| "Beat the bookmaker on goals" (any flavour) | **NO** | Contradicts the thesis; ceiling ~0. |

**Bottom line, quantified:** in the 1M national pool, expect a **small, fragile improvement in expected
percentile/prize**, not a credible run at rank 1 (even an *optimised* 100-entry March-Madness portfolio had only
~2.2% chance of a $1M-pool top prize — a single entry is a lottery ticket whose EV we nudge). In a
tens-of-entrants friends subleague, a **real and worthwhile P(rank=1) lift**. The EV path gets exactly **0**.

---

## 3. Consolidated data-acquisition list

Per direction: **what · where · access · cost · ToS · fits-$20-budget.** "$20 left of $50" with ~16k of the 20k
Odds-API credits remaining; odds cache is **write-once** (never re-burn). Internal/own-code items are $0.

| Direction | Data | Where / access | Cost | ToS / licence | Fits $20? |
|---|---|---|---|---|---|
| **P1 vs_market_rps** | WC2022 + Euro **closing** 1X2 + O/U | The Odds API `/v4/historical/...` (relax `OddsBudgetExceededError`); 10× credits; last snapshot ≤ kickoff | ~$0 incremental: WC2022 ~1–2k cr, +Euros ~3–5k cr (inside 20k) | The Odds API paid ToS; no public redistribution of raw odds; cache write-once | **Yes** |
| **P2 WP9 substrate** | none new — `ScoreGrid`, `TeamStrength`, `GroupStandingProbs`/`TournamentForecast`, topscorer `E[goals]` | in-process Python; reuses `MonteCarloTournament.simulate` + `child_rng` | $0 | own code | **Yes** |
| **P2 topscorer goal sampler** | player→team scoring-share map | derive from WP4 `E[goals]` tables (already ingested) | $0 | internal | **Yes** |
| **P3 field model (cheap)** | market-derived **focal-inflation prior** | our de-vigged grid (already paid); apply focal up-weight κ in a new `scorito_field` builder | $0 | internal | **Yes** |
| **P3 field model (proxy)** | crowd convergence: Pouletips champion %, 45-player topscorer table, per-match recommended scorelines | `pouletips.nl/wk-2026/scorito/` + `/topscorer/`; plain HTML, httpx + selectolax, polite single fetch, write-once | $0 (bandwidth) | **No open licence; commercial content — internal use only, never republish; human sign-off before recurring scrapes** | **Yes (ToS-flagged)** |
| **P3 field model (qualitative)** | editorial focal picks (champion Spain; topscorer Kane/Mbappé) | `blog.scorito.com` (public HTML); Radio Scorito RSS `feed.podbean.com/radioscorito/feed.xml` (picks in audio → low yield) | $0 | public; **do NOT scrape the authenticated app** (login + ToS) | **Yes** |
| **P3 LLM parse (optional)** | turn messy HTML/podcast text → schema | cheap DeepSeek/Qwen via OpenRouter (ADR-0007) | <$0.05 | own key | **Yes** |
| **P4 squad strength** | per-player season xG/npxG/xA/defensive actions, minutes, club | `soccerdata` FBref+Understat (pip/uv, pandas, local cache); **~10 req/min limit, write-once, NEVER in the overnight loop** | $0 | FBref/Understat scrape — non-commercial private use; do not redistribute raw tables; grey vs paid API (document in ADR-0013) | **Yes** |
| **P4 squad join key** | 48 squads **with Club column** | Wikipedia 2026 WC squads (already in `squads.py` — currently **drops** `Club`); add it + guarded club-name crosswalk | $0 | CC BY-SA | **Yes** |
| **P4 historical validation** | event-level xG for past WCs/Euros | StatsBomb open data (git clone / raw JSON; static, no rate limit) | $0 | StatsBomb Public Data User Agreement — non-commercial, attribute "StatsBomb" if published | **Yes** |
| **P5 consensus de-vig** | Pinnacle + `betfair_ex_eu` 1X2 + O/U | The Odds API **live** `eu` region — **already in our cached snapshot** | $0 incremental | The Odds API paid ToS | **Yes** |
| **P5 movement study** | timestamped historical snapshots (5-min since Sep 2022) | The Odds API historical (10×); **probe whether `betfair_ex_eu` exists historically before any large burn** | inside the WC2022/Euro buy above | as P1 | **Yes (capped)** |
| **P5 / DROP** | Betfair Exchange direct (full ladder/volume) | `betfairlightweight`; delayed key free, **Live key £499 one-off** | $0 delayed / £499 live | Betfair Dev Program ToS; UK/EU + KYC | **DROP — redundant with `betfair_ex_eu`** |
| **P6 Bayesian update** | WC2026 group/KO results into the martj42 frame | already-ingested martj42 CSV; freshness risk before R32 → optional small direct fetch | $0 | martj42 CC0 | **Yes** |
| **P6 update baseline** | re-pulled KO 1X2 + O/U each round | existing live odds client (1×), write-once | ~$1–3 total over 5 KO rounds | The Odds API paid ToS | **Yes** |
| **API-Football (deferred)** | squads / lineups / injuries / positions | RapidAPI; free ~100 req/day; Pro ~$19/mo | $0 free / $19 Pro only if KO lineups needed | internal use OK, no redistribution | Free yes; Pro is a separate call |
| **P7 correlation** | none new for the experiment; copula global-ρ re-fit | penaltyblog 1.11.0 (installed); martj42 history | $0 | penaltyblog MIT | **Yes** |

---

## 4. Sequencing recommendation (what to build first post-submission, and why)

**Sequence (all post-submission; none touches the Thursday foreground):**

0. **VERIFY FIRST (cheapest, highest-leverage unknown) — Q-MULTI: how many prediction entries does the pool
   allow?** Check the pool's own rules. **This decides the whole strategy:** with
   **multiple** entries, the aggressive-subleague-vs-mild-national objective **conflict dissolves**
   (run an EV-max entry for the friends pool + a diversified contrarian entry for the national pool, where the
   multi-entry diversification math applies), and **WP9's value roughly doubles.** If **one** entry, WP9 must
   commit to a single global objective. Resolve before scoping WP9 effort. Also verify the **national-pool prize
   curve** (a near-flat top-N curve makes contrarianism nearly worthless; a top-heavy curve makes it dominant).

1. **P1 — `vs_market_rps`.** Build first: cheap, defensive, and it is the **prerequisite reference** that
   licenses every later contrarian deviation and guards against shipping a miscalibrated model. Relax the
   historical-odds guard once (write-once, capped), wire the gate.

2. **P2 — WP9 rich-universe substrate + universe scorer + EV-recovery regression.** Build second: low-risk,
   reusable, and it **empirically validates the decomposition** (`J=E[score]` must reproduce the additive
   optimum — the only falsifiable check we have). This is the substrate everything contrarian depends on.

3. **P3 — Field/ownership model**, gated on Q-MULTI and the prize curve. Build the **cheap market-derived
   focal-inflation prior first** (no scraping), A/B it in backtest, and only add the Pouletips proxy if it moves
   win-prob beyond the market prior. Keep `ev_points`/`expected_rank` as the shippable default (ADR-0009);
   expose `leverage` as a small **bounded, CRN-validated** knob with Monte-Carlo SE bands so a tilt can never
   pass on sampling noise.

4. **P4–P6 (medium/low) — squad strength, market construction, Bayesian updating** as narrow, gated upside:
   squad strength only as a marketless topscorer prior + disagreement flag; market construction only as the
   robust field reference (consensus de-vig, drop direct Betfair); Bayesian updating only in the marketless
   fallback lane. None may blend into the market-anchored strength path until it beats de-vigged closing-odds
   RPS out-of-sample. Author these under **ADR-0013**.

5. **P7 — correlation structure: DROP** for the EV path; keep only the exact-score calibration leg inside
   `vs_market_rps` and an optional global-ρ re-estimate (config value, not architecture).

**The headline ranking, stated plainly:**

> **#1 — the global joint simulation optimizer substrate (WP9 / ADR-0012) + the ownership field model are the
> highest win-probability levers.** Squad-strength and market-construction are **medium** (narrow, gated upside).
> Bayesian-updating and correlation-structure are **low** (largely redundant with the re-pulled efficient market,
> or zero EV impact). And `vs_market_rps` is the cheap defensive prerequisite that makes the #1 lever honest.
