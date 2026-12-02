# ADR-0013 — Data-driven ownership / the field model

**Status:** Proposed

**Date:** 2026-06-09

**Supersedes/extends:** [ADR-0009](ADR-0009-swappable-objective.md) (swappable objective) and
[ADR-0012](ADR-0012-global-joint-simulation-optimizer.md) (global joint simulation optimizer). ADR-0012 declares
that the entire value of the joint optimizer is its non-linear `p_win` / `e_prize` functional, which is undefined
without a **field** (the other entrants). This ADR specifies that field: what an opponent entry is, where the
ownership data to sample opponents comes from (and the honest fact that **measured** ownership does not exist),
and how the result becomes the opaque `ObjectiveContext.field_sim` object the strategy layer already reads.

---

## Context

The win-oriented objectives (`expected_rank`, `p_win`) are inert today: `strategy/objective.py` reads
`getattr(ctx.field_sim, "p_win")` and, finding no `field_sim`, logs `expected_rank` as leverage-inert and falls
back to EV. ADR-0012 builds the engine (rich CRN universes, a universe entry scorer, a swappable functional, local
search) but defers the **opponent model** to here. `P(rank=1)` is *relative to the field*; moving a pick off the
chalk helps only where the field is on the chalk. So the field model is the load-bearing input, and its quality
caps the entire contrarian edge.

### The hard finding: there is no measured ownership

We searched the obvious sources. **Scorito publishes no pick-% / "meest gekozen" / ownership statistics on the
public web** for WK2026 (nor was any surfaced for WK2022 or EK2024). The in-app selection screen *may* show a
"gekozen door X%" figure to logged-in users (common in fantasy UIs), but this is **unverified**, behind auth, and
scraping the authenticated app almost certainly violates ToS — we will not build the automated pipeline on it
(a one-time *manual* capture near deadline is a separate, human-gated question; see Open questions).

Therefore "measured ownership" is **not attainable**, and any field model we ship is a **proxy**. Honesty about
this is structural to the design (ADR-0012 already mandates shipping every contrarian number with its Monte-Carlo
SE and an R6 disclaimer).

### What we *can* get, and how much it is worth

Every accessible "ownership" proxy is itself **derived from bookmaker odds**, so it correlates ≈1:1 with the
de-vigged Dixon-Coles grid we already compute in `scorito_match_model`. There is little *new probabilistic*
information to extract. The crowd's central tendency is market-anchored: the field's modal scoreline ≈ our
market-modal scoreline; the field's champion ≈ the market favourite; the field's topscorer ≈ the top-1 by implied
probability. **The only genuine, exploitable signal is behavioural, not informational: the crowd
over-concentrates on a handful of *focal points* beyond what the market implies** — the round-favourite champion,
draws, the canonical decisive scorelines (1-0 / 2-0 / 3-0), and the single most obvious topscorer. That
over-concentration is exactly what a contrarian functional exploits, and it is *not* visible in the market grid
alone; it has to be added as a deliberate inflation layer.

Candidate data sources, ranked by what they actually add:

| Source | What it gives | Access / cost | Incremental signal | Reliability |
|---|---|---|---|---|
| **Our de-vigged market grid** (`scorito_data.odds` → `scorito_match_model`) | The rational crowd core: market-modal scoreline per match, market champion/topscorer probs | In-repo, offline, $0 (already paid) | This *is* the backbone; everything else is a perturbation of it | High — the crowd's central tendency is market-anchored |
| **Pouletips** (`pouletips.nl/wk-2026/scorito/` + `/topscorer/`) | Structured Monte-Carlo-on-odds tables the herd reads & copies: champion dist (ESP 15.4% / FRA 15.4% / ENG 11.8% / POR 8.9% / BRA 8.9%), a 45-player topscorer table (Mbappé 16.0%, Kane 13.3%, Messi 7.7%, Oyarzabal 7.0%, Haaland 6.7%), and a recommended scoreline+EV per match (BRA-HAI 3-0, GER-CUW 3-0, ESP-CPV 2-0, MEX-RSA 1-0) | Plain server-rendered HTML, no auth, $0 (bandwidth only) | **Low** as probabilities (it is odds-driven, ≈1:1 with our grid). Its real value is identifying the **focal picks** the herd anchors on | Medium-high as a *convergence* proxy; **not** measured ownership — these are model outputs the field copies |
| **Scorito blog** (`blog.scorito.com`) | The editorial "house" picks the casual majority copies: champion = Spain, topscorer = Kane/Mbappé. Strongest single driver of *casual-herd* convergence | Public HTML, $0 | High for *which* focal picks; **zero** quantitative ownership (none published) | High for editorial anchors |
| **Radio Scorito podcast** (`feed.podbean.com/radioscorito/feed.xml`) | 12 WK2026 group-preview episodes (Poule A–L) + a rules episode; editorial lean champion = Spain, topscorer = Kane/Mbappé | Valid RSS 2.0, $0; concrete picks are in **audio**, not text → Whisper to extract | **Low** for structured ownership (descriptions are prose, not picks) | Low — qualitative tie-breaker only; not worth a transcription pipeline for Thursday |

ToS note: Pouletips and the Scorito blog are commercial content with no open-data license. Use must be
**internal-only** (never republish their tables), low-volume (a polite single fetch per page, re-fetched a few
times pre-deadline), provenance recorded in cache meta, and **human-signed-off before any recurring automated
scrape**. We never scrape the authenticated Scorito app.

### EV-efficiency ceiling (be honest)

The inputs are highly efficient, so this is a hard ceiling: the proxy correlates ≈1:1 with the grid, and **~90% of
pool EV sits in the two lowest-separation categories** (match 1424 ≫ standings 721 ≫ topscorer 208 ≫ champion 33)
where everyone scores similarly. The win-prob lever is therefore **real but bounded**:

- **Small friends subleague (tens of entrants):** the single highest lever. De-correlating from the 2–3 obvious
  favourite picks materially raises P(finish alone at #1). Aggressive contrarianism is viable here.
- **~1M national *klassement*:** literal P(rank=1) is near-hopeless regardless; the sane target is
  expected-prize / expected-rank with *mild* leverage (Clair & Letscher 2007). The data we can actually get only
  tells us the field clusters on the market favourite + focal scorelines — much of which we already infer from our
  own grid. Net incremental edge: small but genuine for the `e_prize` functional.

So: **high practical value for the subleague, mostly intellectually-interesting-with-a-small-real-edge for the 1M
pool.** Budget effort to the proxy + focal-point layer, not to chasing real pick-%.

### One entry or several (architectural fork)

With **one entry**, the EV-max-vs-contrarian conflict stays a **single global objective choice**, and
`e_prize`-with-mild-leverage is the sane default (scored once, ranked in every league). With **several entries**,
the conflict **dissolves**: run the optimizer once per entry (an EV entry and a contrarian entry). Which applies
depends on the pool's own rules; it changes how the optimizer is *invoked*, not its internal design.

---

## Decision

Build a **proxy field model** as a small new package `scorito_field` (slotting into ADR-0012's `field.py` slot),
fed by a new `scorito_data` ownership loader, exposed as the opaque `ObjectiveContext.field_sim` object. **All
choices below are provisional.** The EV path and the Thursday entry are untouched (this is opt-in behind
`objective="p_win" | "expected_rank"` + a supplied field model). **Build the cheap, robust version first** — a
market-derived focal-point prior with *no external scraping* — and only add the tip-site scraper if a backtest A/B
shows it moves win-prob beyond the market prior.

### 1. Ownership ingest (new `scorito_data` source, optional)

A new loader satisfying the existing `DataSource` Protocol (`fetch(...) -> RawPayload`, pure `normalize(...)`),
cached **write-once** via `ParquetCache` exactly like `odds.py`, namespace e.g. `pouletips_field` (and optional
`scorito_blog`, `radioscorito_rss`). HTML parsing via the already-present `httpx` plus `selectolax` (or stdlib
`html.parser`) with a **schema/row-count assertion** (e.g. "the topscorer table has ≥40 rows") that raises a typed
`ScoritoError` and triggers graceful fallback if the page structure drifts. A cheap LLM (DeepSeek/Qwen via the
existing OpenRouter client, per ADR-0007) is an *optional* parser for messy HTML / podcast descriptions into the
schema — never on the hot path, only at ingest, cached.

### 2. Ownership schema (new frozen pydantic-v2 models in `scorito_field`)

Provisional shapes, each carrying a **confidence enum and provenance**:

```
Confidence = Literal["measured", "proxy_tipsite", "qualitative_prior"]   # "measured" reserved; not currently attainable

ChampionOwnership:   team_iso3: str; p_pick: float; confidence: Confidence; sources: tuple[str, ...]
TopscorerOwnership:  player_id: str; phase: Phase; p_pick: float; confidence: Confidence; sources: tuple[str, ...]
ScorelineOwnership:  match_id: str; dist: Mapping[tuple[int, int], float]; confidence: Confidence; sources: tuple[str, ...]
FieldModel:          champions: tuple[ChampionOwnership, ...]; topscorers: ...; scorelines: ...; provenance + as_of meta
```

These are the ingest schema. The runtime `field_sim` object (below) is a *derived* artifact, not these raw rows.

### 3. `FieldModelBuilder` — fuse market core + focal inflation + proxy override

A deterministic, offline builder that produces a `FieldModel` by:

1. **Base = our de-vigged market grid** (the rational crowd core): per-match market-modal scoreline distribution,
   market champion probabilities, market topscorer probabilities.
2. **Focal-inflation transform:** up-weight the market-modal scoreline, **draws**, the round-favourite champion,
   and the top-1 topscorer by a calibrated concentration parameter **κ** (provisional; see Open questions). This is
   the *only genuinely additive* layer over the grid — it encodes the behavioural over-concentration the market
   does not.
3. **Tip-site proxy override** where available (Pouletips' published distributions), tagged `proxy_tipsite`;
   otherwise keep the inflated market prior, tagged `qualitative_prior`.
4. **Confidence tagging** on every cell so downstream leverage can be capped by confidence.

The κ inflation is the heart of the model and the riskiest knob — it is a **prior**, anchored to public reasoning
(tip sites describe the favourite as "chosen by tens of percent", the top-1 topscorer "by hundreds"), shipped with
a confidence flag, **never** presented as measured.

### 4. The runtime field object (`ctx.field_sim`)

`FieldModelBuilder` yields the opaque object ADR-0012's `FieldModel.sample(...)` consumes: it draws synthetic
opponent entries from the ownership distributions, scores each on the **same** rich CRN universe tensor, and
computes the entry's `p_win` / `expected_rank` / `expected_prize`. The strategy layer reads it untouched:
`objective.py` already does `getattr(field_sim, "p_win")`, and `StrategyService.build_entry(..., objective=...,
field_sim=field_model, leverage=...)` already routes it to `ObjectiveContext.field_sim`. **No strategy
re-plumbing.**

### 5. Populate the existing hook

`ChampionPick.ownership_estimate: float | None` (already on the contract, currently always `None` in
`tournament/service.py`) is populated from `ChampionOwnership.p_pick`. This is the smallest, highest-leverage first
slice — the champion is the locked, 250-point, single-knob contrarian decision, and ADR-0012 names champion-only
re-ranking under the field as the recommended MVP.

### 6. Graceful degradation (no silent failures)

If the scrape fails, the schema assertion trips, or no tip-site data exists, the builder **falls back to the
market-derived focal-point prior** (pure, no external dependency) and **logs the downgrade** — mirroring how
`ExpectedRankObjective` already logs leverage-inert when no `field_sim` is supplied. The confidence enum drops to
`qualitative_prior` so leverage is automatically reined in. The model is always shippable; it just degrades to "the
crowd ≈ the market grid, slightly over-concentrated on focal points".

### 7. Backtest A/B (don't trust the proxy until measured)

`scorito_backtest` adds an A/B comparing **field-model-on vs market-focal-prior** to quantify the *incremental*
win-prob the tip-site scrape buys before we trust it. Per ADR-0012 / R6, pool rank itself cannot be validated (one
tournament = one sample), so this A/B is directional and must ship with its Monte-Carlo SE; only the universe
scorer's *rule correctness* is hard-validated.

---

## Consequences

- The `expected_rank` / `p_win` objectives get a real (if proxy) field, reusing **three existing hooks with zero
  strategy re-plumbing**: `ChampionPick.ownership_estimate`, `ObjectiveContext.field_sim`, and the
  `p_win`/`expected_rank` objective reads. The EV path and the Thursday deadline are untouched.
- **Honesty is enforced structurally:** the `Confidence` enum makes "this is a proxy, not measured" a first-class
  field; leverage is capped by confidence; downgrades are logged; every contrarian number ships with its MC SE.
- **Highest win-prob lever for the small subleague; modest-but-real for the national pool.** We explicitly do not
  over-claim a measured win probability for the 1M field.
- Cost: one cached HTML fetch (or zero, in the market-prior-only first slice) + a small builder. M effort.
- **Risk of over-trusting a proxy** is real: tilting off EV for an illusory edge. Mitigated by (a) capping leverage,
  (b) the backtest A/B, (c) starting from the market-prior-only version and adding scraping only if it pays.
- The **one-account-one-entry** question changes the *invocation*, not the design: single global `e_prize`-with-mild-
  leverage if confirmed; two separate optimizer runs if multiple entries turn out to be allowed. **Verify before
  committing the architecture.**

## Alternatives considered

- **Scrape the authenticated Scorito app for in-selection "gekozen door X%".** The only path to *measured*
  champion/topscorer ownership (the highest-value data). Rejected for the automated pipeline: behind auth, almost
  certainly ToS-violating, and unverified that it even exists. A one-time *manual* capture near deadline is a
  separate, human-gated option, not part of this design.
- **Use only the de-vigged market grid as the field (no ownership layer at all).** Captures the crowd's central
  tendency for free, but misses the focal over-concentration that is the *entire* contrarian edge. Rejected — but
  it is the correct **fallback** and the correct **first slice**.
- **Whisper-transcribe the 12 Radio Scorito episodes for concrete picks.** High effort, noisy, low yield
  (descriptions are prose, picks are in audio). Not worth it for Thursday; possibly revisited for KO rounds.
- **Treat the proxy as measured and lever hard.** Reckless — the proxy is ≈1:1 with the market and ~90% of EV is in
  low-separation categories. Rejected; leverage is capped by confidence.

## Open questions (gate / resolve in the WP spec)

- **GATING — entries per pool:** how many entries does the pool allow? Check its own rules. If several,
  re-scope to a dedicated contrarian entry rather than a single global tilt.
- Does the app/web selection screen actually display per-pick popularity to logged-in users? If yes, a one-time
  *manual* capture near deadline would give real measured ownership for champion/topscorer — but check ToS first.
- **Calibrate κ:** how much more concentrated is the real crowd than the market on the favourite champion / draws /
  1-0,2-0,3-0 scorelines / top-1 topscorer? Anchor to public reasoning; treat as a prior with a confidence flag.
- Engaged-herd (reads tip sites / podcast) vs casual-herd (copies the Scorito blog default) split — determines
  whether to weight Pouletips-convergent picks or Scorito-editorial picks more heavily.
- Is the tip-site scrape worth automating at all, or does the market-focal-prior alone capture the edge? (The
  backtest A/B decides.)

## Recommendation

**DEFER past Thursday.** Then build as a focused medium-effort layer, **priority 2** — after ADR-0012's WP9
rich-universe substrate and WP7's vs-market RPS. Ship the cheap, robust version first (market-derived focal-point
prior, no scraping) feeding `ctx.field_sim` and `ChampionPick.ownership_estimate`, validated by the backtest A/B;
add the Pouletips scraper only if the A/B shows it moves win-prob beyond the market prior. **Gated** on the
one-account-one-entry verification. **Do not touch the Thursday foreground.**
