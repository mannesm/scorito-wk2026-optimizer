# ADR-0014 — Bottom-up squad-quality strength model (topscorer prior + disagreement flag, NOT a market replacement)

**Status:** Proposed

**Date:** 2026-06-09

**Relates to:** [ADR-0003](ADR-0003-market-anchored-primary.md) (market-anchored λ/μ primary; history model is a
fallback only) — this ADR adds a *second* fallback/auxiliary signal and must respect that ordering.
[ADR-0006](ADR-0006-idempotent-cached-ingest.md) (idempotent cached ingest; network only in `scorito_data`).
[ADR-0011](ADR-0011-exogenous-factors-market-priced.md) (exogenous factors are market-priced — do not re-model).
[ADR-0012](ADR-0012-global-joint-simulation-optimizer.md) (WP9 contrarian engine) — the disagreement flag is a
leverage hint for that engine, surfaced via `ObjectiveContext.field_sim`.

> **All choices below are PROVISIONAL.** This ADR scopes a *post-Thursday* upside feature. It explicitly does
> **not** touch the deadline-critical foreground (player crosswalk, penalty/set-piece flags, champion
> calibration, the group entry submitted before Thu 2026-06-11 21:00 CET).

---

## Context

The thesis (ADR-0003) is that per-match (λ, μ) come from de-vigged 1X2 + O/U market odds inverted to a
fixed-global-ρ Dixon-Coles grid; the penaltyblog history model is a *fallback only*. **Direction #3** asks
whether a **bottom-up squad-quality model** — estimating a national team's attack/defence from its likely-XI
*club-level* metrics (xG, npxG, xGChain, defensive actions), minutes-weighted — is worth building as an
**independent** signal that can disagree with the thin international market.

It is technically very buildable on free, well-supported Python tooling and slots cleanly onto types we already
ship. But the honest verdict drives this ADR: **as a *strength* input it is dominated by the market and adds
≈ 0 to the deadline EV path.** Two facts about our own EV distribution explain why:

- **~90 % of our EV sits in the two LOWEST-separation categories.** For our current entry, EV by category is
  `match toto 1424 >> standings 721 >> topscorer 208 >> champion 33`. Match toto and group standings are buckets
  where the field clusters (everyone scores similarly), and the de-vigged 1X2/O-U **already prices squad quality**.
  An independent strength signal can only move our *rank* where it *beats* the market, and the international
  residual edge over closing odds is small and unproven for short tournaments (see "Efficient-market ceiling").
- **The one high-separation category — topscorer (208 EV, 4:2:1 multiplier, idiosyncratic picks) — has a genuine
  coverage hole the market does not fill.** Anytime-scorer books simply **do not quote bench / squad-fringe
  players**, so `scorito_topscorers` currently falls back to a *flat position default*
  (`TopscorersSettings.prior_for_position`, e.g. `fallback_prior_default = 0.06`). That is exactly where a
  bottom-up `E[goals]` prior is *more informative than nothing* and cannot be charged with "fighting the market"
  (there is no market quote to fight).

So the defensible value is narrow and POST-Thursday:

1. **A principled `E[goals]` prior** for the hundreds of bench/marketless players the anytime-scorer book never
   quotes (today: a flat position default) — reduces degenerate topscorer picks (R8) and differentiates us from
   the field in the only high-separation category. *(improves knockout / national-pool edge later, and the
   small subleague.)*
2. **A market-vs-squad disagreement FLAG** that surfaces value spots in genuinely thin markets (small-nation KO
   legs, far-future / pre-tournament lines, anytime-scorer holes), consumed by the WP9 contrarian engine as a
   leverage hint. *(improves knockout / national-pool edge later.)*
3. **A marketless-match strength fallback.** `orchestration/strengths.py` (`team_strengths_from_grids`) builds
   every team's rating from its market grids and currently has **nothing** for a match with no grid; a squad
   rating is a better fallback there than the league-average zero. *(improves knockout edge later.)*

**The real cost is the data join, not the data.** The 48 final squads carry a **Club** column on the Wikipedia
page, and `scorito_data.squads.parse_squads_html` already reads that header (`_EXPECTED_HEADER` includes
`"Club"`), but the `Player` type drops it: `players_to_csv_rows` emits no club field, so **players.csv has no
club column today**. The squad→club crosswalk must be built first, with the same R8 mis-join discipline we
already use for topscorer names.

### Feasibility vs our stack (high fit)

| Concern | How it fits today |
| --- | --- |
| Network ingest | `soccerdata` is pure-Python, `pip`/`uv`-installable, returns pandas DataFrames, caches to `~/soccerdata/data/`. Drops into a new `scorito_data` fetcher behind the existing `ParquetCache` + `cache_key` write-once pattern (network only in `scorito_data`, ADR-0006). |
| Aggregation | Offline, deterministic numpy/pandas — same posture as the rest of modeling. |
| Output scale | Maps onto the **same** `TeamStrength {attack, defence}` we already use. `orchestration/strengths.py` builds `TeamStrength` via `TeamStrength.from_rating(rating)` where `rating = mean group supremacy (λ_h − λ_a) · rating_scale (=0.5)`; `BASE_GOALS = 1.3`, attack/defence are log multipliers. A squad rating must be calibrated **onto that supremacy-in-log-goals scale**. |
| Topscorer hook | Plugs into `per_match_goal_rate(player, snap, *, fallback_prior=..., settings=...)` as a `club_xG/90 · minutes_share` prior, replacing `settings.prior_for_position(...)` *only for matched players* (keep the position floor). |
| penaltyblog | Unaffected — this is a strength **prior**, not a new model fit, and ρ stays fixed-global (ADR-0008). |

**Wrinkle:** `soccerdata` / FBref readers are **league-centric** (Big-5 + others), not squad-centric, so we fetch
per-league player-season tables once and join to squads ourselves. `worldfootballR` (R) has stronger
*international-match* FBref coverage, but we are a Python shop — prefer `soccerdata` + Understat and accept the
weaker international-match coverage.

### Data sources (all $0, all fit budget; treat raw tables as non-redistributable)

| Source | What it gives | Access / limits | Coverage caveat |
| --- | --- | --- | --- |
| **soccerdata — FBref reader** | Per-player season tables: standard, shooting (xG/npxG), passing/xA, possession, defensive actions (tackles/interceptions); club per player. Richest single free source for this Direction. | `pip`/`uv` install; pandas out; caches to `~/soccerdata/data/FBref`; no auth. **HARD rate limit:** Sports-Reference jails sessions up to 24 h above ~10 req/min; `soccerdata` adds a configurable inter-request pause. A one-off bulk pull of ~10–15 league-season tables is fine **if paced** (several sec/request). | High for Big-5 + recent seasons; brittle to FBref HTML/schema change (same risk class as our Wikipedia squads loader — validate at boundary, raise `UpstreamSchemaError`). International-match coverage weaker in the Python reader than in `worldfootballR`. |
| **Understat** (via soccerdata or direct) | Per-player/team xG, xA, npxG, **xGChain, xGBuildup** — the only free source of xGChain/xGBuildup. | soccerdata Understat reader or direct JSON; pandas out; cached; no auth; lighter rate pressure than FBref. | **EPL/La Liga/Bundesliga/Serie A/Ligue 1/RFPL ONLY.** xGChain is unavailable for the large share of WC squad players in Eredivisie/Liga MX/MLS/Saudi/Championship/Primeira/etc. |
| **StatsBomb Open Data** (`statsbomb/open-data`) | Free event-level data (xG per shot, full event streams) for SELECTED competitions, incl. some historical WCs/Euros. Highest granularity, narrowest scope. | `git clone` / raw GitHub JSON; `statsbombpy`/`socceraction`; no auth, no rate limit (static repo). **Must attribute "StatsBomb" + logo if published; non-commercial.** | Curated subset, not all current club seasons — **cannot** drive a full 48-squad current-form rating. Best as a **historical-international calibration / validation set**, not the live pipeline. |
| **Wikipedia 2026 WC squads** (already wired) | The 48 final squads **with the Club column** — the missing join key. | Already in `squads.py` + `ParquetCache`; CC BY-SA. | Parser reads the `Club` header but `Player`/players.csv **drop it** — add it first. Club-name fuzzy join needs an R8-style guarded crosswalk (mis-join risk applies to club names too). |

> **License note:** FBref/Understat are scraped, non-commercial; StatsBomb requires attribution. A private pool
> entry is fine; do **not** redistribute raw tables or commercialize. This is grey vs a paid API — documented here.

---

## Decision

Adopt Direction #3 as a **narrow, post-Thursday, additive upside feature**, **not** a parallel strength path.
Build only the two defensible pieces; skip the full bottom-up strength model as a market replacement.

**1. Scope it to a topscorer-prior + disagreement-flag feature under ADR-0003 (market stays primary).**
The market-anchored `TeamStrength` path (de-vigged grids → `team_strengths_from_grids` → champion/standings
forecast) **remains primary and unblended**. The squad model is allowed in exactly three roles, in priority order:

- **(a) Topscorer `fallback_prior` (highest value, lowest risk).** For a player matched to a club row, set
  `fallback_prior = club_xG90 · minutes_share` and pass it to `per_match_goal_rate(...)`, replacing
  `settings.prior_for_position(...)` *for that player only*, while keeping the position floor (never let the prior
  go below the position default, to preserve the R8 degenerate-pick guard). Unmatched players keep the flat
  position default.
- **(b) Marketless-match strength fallback.** Where `team_strengths_from_grids` has no grid for a match, fall back
  to the squad rating instead of the league-average zero. This is the *only* place the squad rating touches the
  strength scale, and only when the market is absent.
- **(c) A market-vs-squad disagreement FLAG (not a blend).** Emit a per-team / per-match `disagreement` field
  (squad-implied supremacy minus market-implied supremacy, with a `coverage_fraction` confidence) that the WP9
  contrarian engine / field model reads via `ctx.field_sim` as a leverage hint. It does **not** alter λ/μ.

**Do NOT default-blend the squad rating into the supremacy rating feeding the champion / standings forecast.**
A non-zero blend weight is gated (see (4)).

**2. Minutes-weighted aggregation to `TeamStrength {attack, defence}` on the log-goals scale.**
A new offline, deterministic aggregator (a small `scorito_squad` package, or inside `scorito_match_model`) that:

- joins each squad's players (via the new Club crosswalk) to their club player-season rows;
- computes a **minutes-weighted** per-team attacking number (e.g. minutes-weighted club `xG90` / `npxG90`,
  optionally `xGChain90` where Understat covers it) and a defensive number (minutes-weighted defensive
  actions / club goals-conceded proxy);
- maps both onto the **supremacy-in-log-goals** scale the rest of the system uses, so it is directly comparable to
  the market rating fed to `TeamStrength.from_rating(rating)` (`BASE_GOALS = 1.3`, attack/defence are log
  multipliers; `rating_scale = 0.5` matches `orchestration/strengths.py`);
- applies **explicit shrinkage toward market / league-average for low-coverage squads**, controlled by a
  per-team `coverage_fraction` (the share of squad minutes in well-covered leagues). Low coverage → strong
  shrinkage → the rating collapses toward the market/neutral prior rather than emitting a confident wrong number.

**3. Ingest is write-once and never in the overnight loop.**
The FBref/Understat/StatsBomb fetchers live in `scorito_data` behind `ParquetCache` + `cache_key`, paced under
the FBref rate limit, cached **write-once**. The overnight loop (`scripts/overnight.sh`, ADR-0010) must **never**
re-pull FBref — a re-pull risks a 24 h scraping ban. The aggregator and all downstream use are offline and
deterministic. Validate every upstream table at the boundary and raise `UpstreamSchemaError` on schema drift
(same posture as the Wikipedia loader).

**4. Gate any non-zero strength blend behind the WP7 historical-internationals backtest.**
Extend `scorito_backtest`'s `vs_market_rps` to score the squad model against **de-vigged closing odds** on
historical internationals (StatsBomb open-data WCs/Euros). Promote a blend weight `> 0` into the
champion/standings strength **only if it beats market RPS out-of-sample**. Until then the blend weight is **0**
and the squad model is confined to roles (a)/(b)/(c) above. (This also depends on relaxing the WP1 odds client's
historical-endpoint hard block now the paid tier exists, and wiring WP7's `vs_market_rps` — tracked separately.)

**5. Build the join first (deadline-safe).**
Add `club` to the `Player` model and to `players_to_csv_rows` (it is already parsed off the Wikipedia header), and
build a guarded club-name crosswalk by **reusing the R8-style exact-then-guarded-fuzzy matcher** already in
`scorito_topscorers.expected_goals` (`match_player_to_outcome`, `_normalize`, `SequenceMatcher`). This is the only
piece that *could* touch a foreground file (`squads.py` / players.csv schema); do it as an **additive, optional
column** so it cannot disturb the Thursday crosswalk, and land it after the group entry is submitted unless it is
provably no-risk.

---

## Consequences

- **EV path unchanged; Thursday entry untouched.** Roles (a)/(b)/(c) do not alter the market-anchored λ/μ or the
  champion/standings forecast (blend weight 0 until gated). The deadline foreground is safe.
- **Measurable upside is concentrated in topscorer + contrarian, and is realized post-Thursday.** Win-prob impact
  is **low** for the EV/standings path (the field clusters there and the market already prices squad quality) and
  **low-to-medium** for the topscorer prior + disagreement-flag path. The bankable wins are: fewer degenerate
  topscorer picks (R8), differentiation in the only high-separation category, a strength fallback where the market
  is silent, and a leverage hint for WP9 — all in the small subleague and as mild national-pool leverage.
- **Honesty is structural.** The squad model is firewalled from the market strength by default; it can only beat
  the market where it is *measured* to (the WP7 gate). We do not claim a market-beating goal model for
  internationals — the residual is a **coverage edge** (price the un-priced), not systematic alpha.
- **Effort L, Risk Medium.** Cost is the data join, the calibration onto the log-goals scale, and the coverage
  bookkeeping. Risks (mitigations in parentheses): garbage-in coverage bias toward Big-5-based squads (shrinkage
  by `coverage_fraction`; never drop below the position floor); club-name mis-joins (R8-style guarded matcher);
  FBref ban if the loop ever re-pulls (write-once, never in the loop); scope creep into a parallel strength path
  violating ADR-0003 (blend weight gated to 0); mis-calibration fighting the market (the WP7 gate).

---

## Alternatives considered

- **Default-blend the squad rating into the market strength.** Rejected (for now): violates ADR-0003's
  market-primary ordering and, on the efficient-market evidence below, would most likely *add noise* to the
  high-EV standings/champion path. Only admissible after the WP7 gate proves an out-of-sample RPS win.
- **Build the full bottom-up strength model as a co-equal source and let it disagree freely with the market.**
  Rejected: the de-vigged 1X2/O-U market is a near-unbiased forecaster; an unproven independent strength signal
  in the highest-EV categories cannot be justified against the market on tiny international samples.
- **Use `worldfootballR` (R) for stronger international-match coverage.** Rejected as the live pipeline: we are a
  Python shop. Acceptable only as a one-off offline calibration aid; the live path stays `soccerdata` + Understat.
- **Require xGChain for the rating.** Rejected: Understat covers only 6 leagues, so requiring xGChain would
  zero-out coverage for the many WC players in Eredivisie/Liga MX/MLS/Saudi/Championship/Primeira/etc. Use xGChain
  as an optional enrichment where available, not a requirement; fall back to FBref xG/npxG elsewhere.
- **Skip Direction #3 entirely.** Tempting given the low ceiling, but the topscorer marketless-player prior is a
  genuine coverage hole with no market substitute and the cheapest high-separation differentiation we have, so we
  keep the two narrow pieces and drop the rest.

---

## Efficient-market ceiling (honest)

**Low-to-modest, and for the *strength* path mostly intellectually interesting.** The de-vigged 1X2/O-U market is
a near-unbiased forecaster: the literature consistently finds bookmaker-odds models beat Elo / FIFA-rank /
Elo-goals models for international tournaments (e.g. the 2008 Euro consensus-odds study; the Betting-Odds-Rating-
System paper), with only a few research labs (e.g. KU Leuven DTAI) edging de-vigged odds, and only marginally.
Internationals are thinner than club markets but still heavily traded for major-nation matches. Thinness is real
only for: (a) small-nation knockout legs, (b) far-future / pre-tournament lines before sharp money arrives, and
(c) anytime-scorer books that **don't quote bench players**.

**The residual edge for internationals is therefore NOT systematic alpha over closing odds; it is a COVERAGE
edge (price the un-priced) plus a small disagreement edge in thin spots.** Quantitatively: expect **≈ 0 RPS
improvement vs de-vigged closing odds on well-traded matches**. The bankable value is the marketless-player
topscorer prior and a leverage signal worth a modest bump in the contrarian / expected-prize functional — not a
market-beating goal model. This is why the strength blend is gated to 0 until the WP7 backtest proves otherwise.

---

## Open questions

- **Coverage fraction.** What share of the 48 final squads' minutes is in Understat-covered leagues (xGChain
  available) vs FBref-only vs neither? This caps coverage and the shrinkage; only quantifiable after the Club
  join. Likely solid for European-heavy squads, poor for Liga MX/MLS/Saudi/African-domestic-heavy squads.
- **Calibration.** Can club `xG/90` be mapped onto the international log-goals (`BASE_GOALS` / `TeamStrength`)
  scale well enough to *beat the flat position prior* out-of-sample? Needs the WP7 `vs_market_rps` backtest on
  StatsBomb historical WCs before any non-zero blend weight.
- **Role change.** A club super-sub who starts for his country, or a club star benched nationally — minutes-
  weighting by *club* minutes can misrank national-team roles. Do we need lineup/role priors (deferred
  API-Football Pro, ~$19)?
- **Does the disagreement flag actually improve WP9's `P(beat field)`,** or just add variance? Only answerable
  once WP9's rich-universe scorer + field model exist.
- **Multiple entries per user.** Confirm whether Scorito allows multiple teams per user. If yes, a squad-quality-
  driven aggressive entry could be a *separate* subleague team, materially raising this Direction's value and
  resolving the two-competitions conflict.

---

## References

- soccerdata (FBref/Understat/ClubElo/Sofascore readers; pandas + local cache): https://github.com/probberechts/soccerdata
- soccerdata FBref reader docs (leagues, stat types, caching): https://soccerdata.readthedocs.io/en/latest/datasources/FBref.html
- Sports-Reference / FBref bot policy (~10 req/min, up to 24 h jail): https://www.sports-reference.com/bot-traffic.html
- Understat (xG, xA, npxG, xGChain, xGBuildup — 6 leagues only): https://understat.com/
- StatsBomb open data (some WCs/Euros; non-commercial + attribution): https://github.com/statsbomb/open-data
- worldfootballR (R; stronger FBref international coverage): https://github.com/JaseZiv/worldfootballR
  · internationals guide: https://jaseziv.github.io/worldfootballR/articles/fbref-data-internationals.html
- Betting Odds Rating System (odds beat Elo-odds > Elo-goals): https://pmc.ncbi.nlm.nih.gov/articles/PMC5988281/
- 2018 WC random-forest with team-ability params (odds-based features dominate): https://arxiv.org/pdf/1806.03208
