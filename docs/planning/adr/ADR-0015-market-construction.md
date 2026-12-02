# ADR-0015 — Market construction: sharp/exchange consensus + line-movement (de-vig the field reference, don't beat the close)

**Status:** Proposed

**Date:** 2026-06-09

**Relates to:** [ADR-0003](ADR-0003-market-anchored-primary.md) (market-anchored λ/μ primary),
[ADR-0004](ADR-0004-multiplicative-devig.md) (multiplicative de-vig only),
[ADR-0006](ADR-0006-idempotent-cached-ingest.md) (idempotent write-once odds cache),
[ADR-0012](ADR-0012-global-joint-simulation-optimizer.md) (the contrarian engine — this ADR supplies its *field reference*).
All choices below are **provisional**.

---

## Context

Our λ/μ source of truth is de-vigged market odds (ADR-0003), inverted per match to a fixed-ρ Dixon-Coles grid.
Today the de-vig (`scorito_match_model.devig.devig`) picks a **single preferred book** per market —
`_pick_1x2(snapshot, settings.preferred_bookmaker)` and `_pick_totals(...)` with
`MatchModelSettings.preferred_bookmaker = "pinnacle"`, falling back to a median across books only when the
preferred one is absent. It does **not** blend the sharpest sources, and it uses **no line-movement signal**.

The question this ADR settles: *can we build a sharper "true p" (and a defensible field reference) by
constructing a **consensus of sharp sources** plus a **closing-line-movement** signal, and is it worth it?*

### What is actually available, and at what cost

- **Pinnacle (`pinnacle`) and Betfair Exchange EU (`betfair_ex_eu`) are BOTH already in the `eu` region we
  already query.** They already land in `OddsSnapshot.quotes`; `devig()` simply ignores everything but the one
  preferred book. The Odds API charges **markets × regions, independent of how many bookmakers come back**
  (`OddsBudget.cost(markets, regions)` in `scorito_data.odds`), so adding Betfair to the blend is **zero extra
  credits**. "Sharper true p" is therefore a *code change inside `devig()` over snapshots we already cache* —
  not a new data source, not a new auth surface.
- **Line movement / closing line** requires the **historical** endpoint
  (`/v4/historical/sports/soccer_fifa_world_cup/odds?date=<ISO>`), which costs **10× credits** and is currently
  **hard-blocked**: `fetch_odds(..., historical=True)` raises `OddsBudgetExceededError` unconditionally (the
  free-tier budget trap). With the paid 20k tier acquired (~$20 of $50 left, ~16k credits), WC2022 1X2+totals
  is ~1–2k credits and +Euro2024 ~3–5k — comfortably inside budget, one-time burn, write-once cache. The
  historical feed returns the *nearest snapshot ≤ date* (5-min snapshots since Sep 2022; no dedicated
  closing-line selector), so "closing" = the last snapshot strictly before `kickoff_utc`.
- **Direct Betfair Exchange API (betfairlightweight).** A free *delayed* app key works without a funded account
  but is read-only/dev-only; a *Live* key is a **£499 one-off non-refundable** fee plus a Betfair account, and
  read-only Live access is not permitted. This is **redundant**: `betfair_ex_eu` already gives us the exchange
  price inside our existing feed.

### The honest ceiling (stated up front so nobody mistakes this for alpha)

The efficient-market ceiling here is **low and well-evidenced**. Pinnacle closing odds correlate ~r²≈0.997 with
realized frequencies across ~398k football games; *beating the close (positive CLV) is the accepted definition
of skill, and most public/statistical models do not achieve it.* Exchanges edge out fixed-odds books mainly
**in-play / late**; the pre-match Pinnacle close is the benchmark, not something we beat. The realistic win is
**(a)** a slightly-more-robust consensus "true p" that is *no worse* than Pinnacle-alone and is defensible as
the field-beating reference for contrarian deviations, and **(b)** an honest **vs-market RPS** number telling us
how close our model already is. Framing any of this as "beating the bookmaker on goals" contradicts the project
thesis (ADR-0003) and is not a points source.

### Why even a real RPS gain barely moves win-probability (impact: LOW)

Per the project's own EV decomposition (match 1424 ≫ standings 721 ≫ topscorer 208 ≫ champion 33), **~90% of
expected points sit in match-toto + group-standings — the lowest-separation categories where the entire field
uses similar market-anchored numbers.** Three compounding reasons sharper λ/μ barely changes rank:

1. **The sources are already near-optimal.** A Pinnacle+Betfair consensus over Pinnacle-alone captures, at best,
   low-single-digit RPS basis points — often inside Monte-Carlo noise.
2. **Lowest-separation categories.** Marginally sharper `p` barely changes finishing rank when everyone is
   anchored to the same market.
3. **Toto/exact scoring is coarse and non-stacking** (correct *result* vs exact score, take-the-higher). It is
   *insensitive to small probability shifts*: you only gain by **flipping the modal outcome**, which sharper-
   but-agreeing books rarely do.

**The genuine value is as a prerequisite/guardrail, not standalone points.** A contrarian deviation (WP9,
ADR-0012) is only justified if *our* `p` is genuinely sharper than the *field's*. A defensible consensus "true
p" plus a *passing* vs-market RPS gate is the **licence to deviate** — the "sharper field reference" that the
non-linear functional `J(entry) = P(beat field) / E[prize]` relies on.

---

## Decision

Adopt a three-part, **provisional**, **post-Thursday** plan. None of it touches the deadline-critical foreground
(player crosswalk, champion calibration, Thursday 21:00 CET group submission); the consensus blend is opt-in
behind a settings flag and degrades to today's exact behaviour when only one sharp book is present.

### 1. Consensus-of-sharps de-vig (BUILD — cheap, defensible, zero extra credits)

Add a **consensus mode** to `scorito_match_model.devig` that stays strictly inside ADR-0004 (multiplicative
de-vig) and emits the **same** `DevigResult(p_home, p_draw, p_away, p_over_2_5, total_line)` consumed unchanged
by `invert.grid_from_devig → ScoreGrid`:

- `_pick_sharp_books(snapshot)` returns the subset of `OddsSnapshot.quotes` whose bookmaker is in
  `settings.sharp_bookmakers` (provisional default `["pinnacle", "betfair_ex_eu"]`).
- De-vig **each** sharp book *separately* via the existing `_multiplicative`, then **combine** the resulting
  probability vectors (`[p_home, p_draw, p_away]` and `[p_over, p_under]`) into one `DevigResult`. Mean vs median
  is an **open question** (median is more robust to a stale/thin Betfair quote) — decide *empirically on the
  backtest*, do not hardcode a winner.
- **Degrade gracefully:** when only one sharp book is present (Betfair EU is sometimes thin/absent for a WC
  fixture), fall through to the current single-book `_pick_1x2`/`_pick_totals` path — preserving today's
  behaviour and existing tests.
- **Auditability:** extend `devig_books_used()` (which already feeds `ScoreGrid.provenance`) to list *every*
  book used in the blend, so any consensus number is traceable to its sources.
- **Config:** add `MatchModelSettings.sharp_bookmakers: list[str]` and `MatchModelSettings.devig_consensus: bool`
  (default **off**, so nothing changes until explicitly enabled and validated). No change to `DevigResult`, no
  change to `invert`, no penaltyblog change (`pb.implied` is already wrapped by `_multiplicative`).

### 2. vs-market RPS as the MANDATORY validation gate (WIRE — the licence-to-deviate test)

Relax the historical hard-block and wire the efficiency benchmark the gate already expects:

- `scorito_data.odds`: replace the unconditional `OddsBudgetExceededError` on `historical=True` with a
  **budgeted** path — charge 10× via `OddsBudget.cost`, write-once cache (ADR-0006), guarded by a settings flag
  so the free-tier trap stays **default-on**. The request shape (regions, markets, `oddsFormat`, cache key) is
  otherwise identical to `fetch_odds`.
- `scorito_backtest`: implement `vs_market_rps` in `walkforward`/`service` — for each past match fetch the
  closing-ish historical snapshot (last snapshot strictly before `kickoff_utc`), de-vig it **the same
  consensus/single way our model is configured**, compute market RPS, and set `CalibrationReport.vs_market_rps`.
- The gate already consumes it: `backtest.gate.build_checks` emits the `beats_market` `ThresholdCheck` whenever
  `vs_market_rps` is present (`blocking=settings.beats_market_blocking`, informational by default since the
  market-anchored core *is* the market). **Rule:** no claimed edge — least of all any contrarian deviation —
  may move a pick until it beats the **Pinnacle closing line out-of-sample** (not the opener) on this gate.

### 3. Closing-line-movement signal (RESEARCH-ONLY — capped, gated, may prove nothing)

Treat opening→closing movement as a *single cheap, capped experiment*, not a production feature:

- One **probe call** first to verify whether the historical feed actually carries `betfair_ex_eu` for
  WC2022/Euro2024 (it may be Pinnacle-only — see open questions) **before** any larger burn.
- Cap the historical credit burn explicitly; cache write-once so a null result is a one-time cost.
- Any movement-derived signal must clear the **same** vs-market RPS gate against the **close** out-of-sample
  before it is allowed to touch a pick. Default expectation: **it will not**, and we will say so.

### 4. ADR-0012 consistency (no Objective-hook change)

This ADR supplies the "sharper field reference" that justifies WP9 contrarian deviations. It passes **nothing
new** through the `Objective` hook — `ObjectiveContext.field_sim` is unchanged. The consensus `p` is consumed
upstream, in `devig()` → `ScoreGrid`; the contrarian functional reads the same grids it always would.

---

## Consequences

- **EV path:** ~0 standalone points (the LOW-impact verdict above). We state this plainly rather than overclaim.
- **WP9 enablement:** we gain a *defensible* field reference and a *measured* "how close are we to the market"
  number — the structural precondition for ever justifying a contrarian tilt. This is the real payoff.
- **Cost:** consensus blend = $0 incremental + ~M engineering (one module, behind a flag, tests preserved by the
  single-book fallback). Historical wiring = a one-time, capped, write-once credit burn well inside ~16k
  remaining. Direct Betfair API = **dropped** (£499 / redundant / new auth surface against "one entry, minimal
  surface").
- **Honesty enforced structurally:** every claimed edge is gated on out-of-sample vs-market RPS against the
  *close*. We do not let ourselves believe a movement signal that is just noise vs an already-efficient line.
- **Foreground untouched:** consensus mode ships **default-off**; the historical block stays **default-on**;
  Thursday's group entry is built exactly as today unless we deliberately flip the flags post-submission.

## Alternatives considered

- **Keep Pinnacle-only (status quo).** Zero cost, but no consensus robustness and no field-reference story for
  WP9. The consensus blend is near-free and defensible, so we prefer it — *as a guardrail, not for points.*
- **Direct Betfair Exchange API (betfairlightweight, Live key).** Rejected: £499 one-off, new auth/ingest path,
  and **redundant** — `betfair_ex_eu` is already in our `eu` snapshot. (Delayed dev key: read-only/dev-only,
  still redundant.)
- **Blend more books (full market median across all bookmakers).** Rejected as default: mixing soft/margined
  books *dilutes* the sharp signal; "sharp consensus" ⊃ "all books" is the wrong direction. The median-across-
  books fallback already exists for the *missing-preferred-book* case only.
- **Train a model to beat the close.** Rejected (consistent with ADR-0003): r²≈0.997 close; overfit-on-128-WC-
  matches trap; contradicts the thesis.
- **Power/Shin de-vig instead of consensus.** Out of scope — ADR-0004 stands; this ADR changes *which books*,
  not *which normalization*.

## Risks

- **Overfitting a movement signal on tiny n** (~128 WC2022 matches) — the classic public-model trap. *Mitigation:*
  every edge gated on out-of-sample vs-market RPS against the **close**; cap the historical burn; expect a null.
- **Betfair EU absent for a fixture** → consensus must degrade to Pinnacle-only (the single-book fallback).
- **Mistaking the delayed Pinnacle public scrape for the true close.** The live feed note ("odds from public
  website which may incur a delay") means only the *historical* endpoint approximates the close; the live snapshot
  near the Thursday deadline is *not* a closing line.
- **Burning historical credits on a study that proves no edge.** *Mitigation:* probe-first, cap, write-once.

## Open questions (provisional; resolve before/within implementation)

- Does the **historical** feed carry `betfair_ex_eu` for WC2022/Euro2024, or only `pinnacle`? (Determines whether
  a Betfair-movement study is even feasible.) Verify with one cheap probe call before any large burn.
- **Mean vs median** when blending de-vigged Pinnacle + Betfair probability vectors — decide empirically on the
  backtest (median is more robust to a stale/thin quote).
- How to define "closing" from 5-min snapshots without an exact-close selector — last snapshot strictly before
  `kickoff_utc`? Confirm WC2026 kickoff timestamps are present in our fixtures to align.
- Does a consensus blend ever **disagree with Pinnacle-alone enough to flip a modal 1X2 outcome** (the only case
  where coarse toto scoring would actually change a pick)? Quantify on cached `eu` snapshots — if ~never, the EV
  path value is ~0 and this is purely a WP9/contrarian-licence tool.
- For the late-refresh command near the Thursday deadline, should the *final* pre-deadline refresh weight Betfair
  (true peer-to-peer, less delay) higher than the delayed Pinnacle scrape? Out of scope for Thursday; relevant to
  `scorito refresh`.

## Key references

- The Odds API v4 usage guide — cost = markets × regions; historical = 10× per region per market;
  `/v4/historical/sports/{sport}/odds` returns nearest snapshot ≤ date. <https://the-odds-api.com/liveapi/guides/v4/>
- The Odds API bookmaker keys — `pinnacle` (eu), `betfair_ex_eu` (eu); Pinnacle note "odds from public website
  which may incur a delay". <https://the-odds-api.com/sports-odds-data/bookmaker-apis.html>
- The Odds API historical data — 5-min snapshots since Sep 2022; `soccer_fifa_world_cup` from 2022-04-03; no
  dedicated closing-line selector. <https://the-odds-api.com/historical-odds-data/>
- Betfair Developer Program — free *delayed* app key (dev, no funded account); *Live* key £499 one-off
  non-refundable; read-only via Live key not permitted.
  <https://support.developer.betfair.com/hc/en-us/articles/115003864531>
- `betfairlightweight` (Betfair API-NG Python wrapper incl. historic endpoint). <https://pypi.org/project/betfairlightweight/>
- Pinnacle closing odds r²≈0.997 vs outcomes over ~398k football games.
  <https://godsofodds.com/en/previews/how-accurate-are-pinnacle-s-closing-odds>
- CLV / beating the close as the skill benchmark (most do not).
  <https://www.pinnacleoddsdropper.com/blog/closing-line-value--clv-demystified-by-expert-joseph-buchdahl>
- Exchange odds informational efficiency / in-play vs pre-match.
  <https://www.sciencedirect.com/science/article/abs/pii/S0169207021000996>
