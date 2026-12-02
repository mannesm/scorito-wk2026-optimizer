# WP1 — Data ingest (`scorito_data`)

**Tier:** foundation · **Deadline relevance:** Hard blocker for 2026-06-11 — every modeling package
(WP2–WP6) needs fixtures, odds, and player→position data, and they can only stay deterministic/offline
if WP1 isolates all network IO first. · **Depends on:** [WP0 contracts](../03-data-contracts.md)
(types + crosswalk loaders + enums + errors). Downstream consumers: [WP2 match_model](../02-repo-skeleton.md),
WP3 scorelines, WP4 topscorers, WP5 tournament, WP7 backtest.

> Status: **PROVISIONAL.** Module boundaries and the cache/loader contract are firm enough for parallel
> work; library-call internals and the LLM-crosswalk approach are overridable by the implementation/
> deep-research agent. Locked vs open is marked per item in §7.
> Lives at `packages/data/src/scorito_data/` (see [02-repo-skeleton](../02-repo-skeleton.md)).

---

## 1. Scope — does / does NOT

**DOES** (this package is the *only* place in the repo that touches the network or the local cache):

- Owns an **idempotent parquet cache** keyed by `source + params + date` (ADR-0006). Raw payload
  (JSON/CSV bytes) is written verbatim first, then the normalized parquet; a cache hit short-circuits
  all network IO. The Odds API charges per call, so **a cached snapshot is never re-fetched**.
- **Loaders** (one module each), each returning contract objects, never raw frames across the package
  boundary:
  - `martj42.py` — results / goalscorers / shootouts / former_names from `raw.githubusercontent.com`
    (CC0, no key). Filters future `score=NA` rows, encodes neutral flags, marks host MEX/CAN/USA games
    non-neutral, reconciles renames via `former_names.csv`.
  - `odds.py` — The Odds API client (`soccer_fifa_world_cup`, EU region, free 500-credit tier) with a
    **credit counter** (`markets × regions`) and a **hard budget guard** that refuses a call that would
    exceed the configured budget.
  - `squads.py` — Wikipedia "2026 FIFA World Cup squads" scraper → player → position/team rows.
  - `elo.py` — Kaggle `saifalnimri/international-football-elo-ratings` loader (CC0) + a hook for the
    post-2025-12-13 extension and a name crosswalk to martj42.
- `llm.py` — OpenRouter `httpx` OpenAI-compatible helper (CHEAP DeepSeek/Qwen) used **only at build
  time** to draft the player crosswalk; not on the hot path.
- `service.py` — assembles loader output into the contract objects [`FixtureDraw`](../03-data-contracts.md#3-teams-fixtures-players-schemaspy--crosswalkpy),
  [`OddsSnapshot`](../03-data-contracts.md#4-odds--match-probabilities-schemaspy), and
  [`Player`](../03-data-contracts.md#3-teams-fixtures-players-schemaspy--crosswalkpy) (a `DataBundle`).

**Does NOT**:

- No modeling: no de-vig, no λ/μ inversion, no Dixon-Coles fit, no score grids (that is
  [WP2 match_model](../02-repo-skeleton.md); WP1 produces raw `OddsQuote`/`OddsSnapshot`, not
  `DevigResult`/`ScoreGrid`).
- No EV / picks / Monte Carlo (WP3–WP6).
- No definition of contract types or the team/player crosswalk *files* — those are authored and committed
  in WP0 (`data/static/*.csv`). WP1 *consumes* `resolve_team` / `resolve_player`; `llm.py` only *drafts*
  the player crosswalk for a human/agent to review before WP0 commits it.
- No live lineup/injury feed (API-Football is **dropped from MVP**, per [research §3](../01-research-brief.md);
  revisit only for knockout lineups).
- No submission / Playwright (that is WP6/upside).

---

## 2. Inputs / Outputs

**Inputs (external, not contract types):**

- martj42 raw CSVs (`results.csv`, `goalscorers.csv`, `shootouts.csv`, `former_names.csv`) over HTTPS.
- The Odds API JSON (`/v4/sports/soccer_fifa_world_cup/odds`).
- Wikipedia squads HTML.
- Kaggle Elo CSV (`date,team,rating,change`).
- Config (`scorito_data.config.DataSettings`, `pydantic-settings`): `ODDS_API_KEY`, `ODDS_BUDGET_CREDITS`
  (default 500), `ODDS_REGIONS` (default `["eu"]`), `ODDS_MARKETS`, `KAGGLE_*` (optional), `LLM_API_KEY` /
  `LLM_BASE_URL` / `LLM_PROVIDER_NAME` / `LLM_DEFAULT_HEADERS`, `CACHE_DIR` (default `data/cache/`),
  `CACHE_TTL_HOURS` per source, `NETWORK_DISABLED` (test/offline kill-switch).

**Inputs (contract types consumed, all from [WP0](../03-data-contracts.md)):**
[`TeamRef`](../03-data-contracts.md#3-teams-fixtures-players-schemaspy--crosswalkpy),
[`Position`](../03-data-contracts.md#1-enums-enumspy),
[`Region`](../03-data-contracts.md#1-enums-enumspy),
[`MarketKey`](../03-data-contracts.md#1-enums-enumspy),
[`Confidence`](../03-data-contracts.md#1-enums-enumspy), plus the crosswalk loaders
`resolve_team(name) -> TeamRef`, `resolve_player(...) -> Player`, and the error base class from
`scorito_contracts.errors`.

**Outputs (contract types produced):**

- [`FixtureDraw`](../03-data-contracts.md#3-teams-fixtures-players-schemaspy--crosswalkpy)
  (`matches: list[Match]`, `groups: dict[str, list[TeamRef]]`) — 72 group matches + the group map.
- [`OddsSnapshot`](../03-data-contracts.md#4-odds--match-probabilities-schemaspy)
  (`match_id`, `pulled_at_utc`, `region`, `quotes: list[OddsQuote]`) — one per match per pull.
- [`Player`](../03-data-contracts.md#3-teams-fixtures-players-schemaspy--crosswalkpy)
  list (each carries `position` + `position_source: Confidence`).
- A `DataBundle` aggregate (see §3) — convenience container the orchestrator passes downstream.
- Side outputs (not cross-package contracts): historical results/goalscorers/shootouts as typed rows
  for WP2's history fallback and WP7 backtest; an Elo rating table; a *draft* player-crosswalk CSV for
  WP0 to review/commit.

Producing `Match` requires `kickoff_utc`, `phase`, `group`, `neutral`, `home`/`away` as `TeamRef`. martj42
gives matchups + neutral flags but **not always reliable kickoff times** — see §4 and §7 (OPEN-3).

---

## 3. Public interface

Concise signatures (illustrative — implementation agent may refine). Async where IO-bound (`httpx`);
sync OK for pure-CSV parse. All public surface re-exported via `__all__` in `__init__.py`.

```python
# interface.py — the Protocol every loader satisfies
class DataSource(Protocol):
    name: str                                  # cache namespace, e.g. "martj42_results"
    async def fetch(self, *, params: Mapping[str, Any], as_of: date) -> "RawPayload": ...
    def normalize(self, raw: "RawPayload") -> Any: ...   # -> typed rows / contract objects

# cache.py — idempotent parquet cache (ADR-0006)
def cache_key(source: str, params: Mapping[str, Any], as_of: date) -> str: ...   # stable hash
class ParquetCache:
    def get(self, key: str) -> "CacheEntry | None": ...        # None = miss
    def put_raw(self, key: str, raw_bytes: bytes, meta: dict) -> None: ...
    def put_frame(self, key: str, frame: "pd.DataFrame", meta: dict) -> None: ...
    def is_fresh(self, key: str, ttl_hours: float | None) -> bool: ...

# martj42.py
async def load_fixture_draw(*, as_of: date = ...) -> FixtureDraw: ...      # 72 group matches, NA filtered
async def load_history(*, as_of: date = ...) -> "HistoryFrames": ...       # results+goalscorers+shootouts

# odds.py
class OddsBudget:                              # credit counter + hard guard
    def cost(self, *, markets: int, regions: int) -> int: ...      # = markets * regions
    def reserve(self, credits: int) -> None: ...                   # raises OddsBudgetExceededError
    @property
    def remaining(self) -> int: ...
async def fetch_odds(*, markets: list[MarketKey], regions: list[Region],
                     as_of: date, budget: OddsBudget) -> list[OddsSnapshot]: ...

# squads.py
async def load_squads(*, as_of: date = ...) -> list[Player]: ...           # position_source=PROVISIONAL

# elo.py
async def load_elo(*, as_of: date = ...) -> "EloTable": ...                # date,team,rating,change

# llm.py — OpenRouter CHEAP helper (build-time only)
async def draft_player_crosswalk(unmatched: list[str], candidates: list[TeamRef]) -> list["CrosswalkRow"]: ...

# service.py
@dataclass(frozen=True)
class DataBundle:
    fixtures: FixtureDraw
    odds: list[OddsSnapshot]
    players: list[Player]
    history: "HistoryFrames"
    elo: "EloTable"
async def build_bundle(settings: DataSettings, *, as_of: date,
                       want_odds: bool = True) -> DataBundle: ...
```

---

## 4. Key implementation notes

Concrete facts pulled from [01-research-brief](../01-research-brief.md) (§3, §2).

**martj42 (`raw.githubusercontent.com`, CC0, no key, updated through 2026-06-08):**

- `results.csv` cols (exact): `date,home_team,away_team,home_score,away_score,tournament,city,country,neutral`.
  ~49,445 rows, 1872→2026. **Future fixtures have `home_score`/`away_score` = `NA` — FILTER for history;
  KEEP for the WC2026 draw** (that is how the 72 matches are obtained). Split on score-is-NA, not on date.
- `goalscorers.csv` cols (exact, **8 columns incl. `minute`** — the original 7-col brief was wrong):
  `date,home_team,away_team,team,scorer,minute,own_goal,penalty`. Parse `minute` (used by WP4 / xG priors).
- `shootouts.csv`: `date,home_team,away_team,winner,first_shooter`. Knockout shootouts do **not** count toward
  recorded score ([research §1, Medium](../01-research-brief.md)) — kept for the history model only.
- `former_names.csv`: `current,former,start_date,end_date` — use for rename reconciliation.
- **Naming rule (gotcha):** team columns use **CURRENT** names; the venue `country` column uses the
  **HISTORICAL** name. Join teams on `home_team`/`away_team` → `TeamRef.martj42_name` via WP0 crosswalk;
  do **not** join on `country`.
- **Neutral flags:** `neutral` column already encodes host non-neutral games (verified). Hosts:
  **Mexico → Group A, Canada → Group B, United States → Group D**, all `neutral=False` for their home
  games ([research §2, LOCKED](../01-research-brief.md)). Cross-check against `config/tournament_2026.yaml`
  rather than re-deriving; if a host home game shows `neutral=True`, raise (no silent fix).

**The Odds API (free Starter tier):**

- Sport key **`soccer_fifa_world_cup`**, region **`eu`** (Pinnacle is in EU). Markets available:
  `h2h` / `h2h_3_way` (1X2), `totals` (O/U 2.5), `spreads`, `btts`, `player_goal_scorer_anytime`.
- **NO correct-score / exact-score market exists** — WP1 must not request one; scorelines are modeled
  downstream from 1X2 + O/U ([research §3, LOCKED](../01-research-brief.md)).
- **Credit cost = `markets × regions`** per live call (e.g. `h2h`+`totals`, 1 region = 2 credits). Free tier
  = **500 credits/month**. `OddsBudget` enforces this with a hard guard. The **historical endpoint costs
  10×** — `fetch_odds` must refuse historical pulls under the free key (the backtest budget trap); WP7
  backtests run on recorded fixtures, not live historical odds.
- For the group MVP, the cheap default is `markets=[h2h, totals]`, `regions=[eu]` → 2 credits/match; pulling
  all 72 once ≈ 144 credits, comfortably inside 500. `player_goal_scorer_anytime` is +1 market/region
  (used by WP4) — budget guard makes the cost explicit before the call.
- Compute de-vig downstream (WP2 `pb.implied`), not here; never pay a no-vig vendor.
- Each event in the JSON response → one `OddsSnapshot(match_id=event_id, pulled_at_utc=now, region=eu,
  quotes=[OddsQuote per market×bookmaker])`. Match the odds-API event to the martj42 `Match` via team names
  (WP0 crosswalk) + kickoff; record any unmatched event rather than dropping silently.

**Wikipedia squads (free):** "2026 FIFA World Cup squads", final squads confirmed **2026-06-02**, all
48×26 players with position + club. Position string → [`Position`](../03-data-contracts.md#1-enums-enumspy)
(GK/DEF/MID/ATT) via a normalization table; emit `position_source=Confidence.PROVISIONAL` (R8: a
GK/DEF/MID/ATT misclass flips topscorer EV up to 4×, so positions get a manual spot-check before WP4 trusts
them). Wikipedia HTML is fragile — smoke-test the table selector; cache the raw HTML so a layout change is
diagnosable.

**Elo (Kaggle `saifalnimri/international-football-elo-ratings`, CC0):** cols `date,team,rating,change`.
**Ends 2025-12-13 → must be extended for 2026** and needs a **name crosswalk to martj42** (use
`TeamRef.elo_name`). Kaggle CLI needs `KAGGLE_*`; if absent, Elo is optional (history fallback degrades to
penaltyblog's own `pb.ratings.Elo` computed from martj42 results — WP2's concern, but WP1 must not hard-fail
when Elo is missing).

**`llm.py` (OpenRouter, CHEAP):** `httpx.AsyncClient` against the OpenAI-compatible OpenRouter endpoint;
env `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_PROVIDER_NAME` / `LLM_DEFAULT_HEADERS`; default capability profile
**CHEAP (DeepSeek/Qwen)** ([decision log](../00-decision-log.md)). Used **once, at build time** to draft
fuzzy player-name → `TeamRef` matches for the crosswalk; output is reviewed and committed by WP0, never
trusted live. Backoff + jitter, honor `Retry-After`, structured errors — no silent failures.

**Cache (ADR-0006):** key = stable hash of `source + sorted(params) + as_of`. Write raw bytes (`.json`/
`.csv`/`.html`) + a sidecar meta (`fetched_at`, `source`, `params`, `credits_spent`) **then** the parquet.
`get()` returns a hit if present and `is_fresh`; otherwise `fetch`. With `NETWORK_DISABLED=True` (tests), a
miss raises `NetworkDisabledError` instead of hitting the network — this is what makes downstream packages
deterministic offline. martj42/Wikipedia/Elo cache by `as_of` date (free to re-pull within TTL); odds cache
is **write-once per (params, pull-timestamp)** and never auto-refetched.

**Resilience / observability ([decision log](../00-decision-log.md)):** `httpx` with exponential backoff +
jitter, honor `Retry-After`; `structlog` JSON with `trace_id`; custom exception hierarchy extending
`scorito_contracts.errors` (see §7 LOCKED-err). Every failure is loud and typed; no empty-result-on-error.

---

## 5. Acceptance criteria (checkable by the overnight loop)

1. **Zero network in tests.** Every loader replays from a recorded fixture under `tests/fixtures/`; the full
   WP1 test suite passes with `NETWORK_DISABLED=True` and **no socket** is opened (assert via a
   socket-blocking fixture / `pytest-socket`). A cache miss with network disabled raises
   `NetworkDisabledError`.
2. **martj42 NA rows filtered.** `load_history()` contains zero rows where `home_score`/`away_score` is NA;
   `load_fixture_draw()` returns **exactly 72** group matches (the NA-scored WC2026 rows), grouped into
   **12 groups of 4** (A–L) in `FixtureDraw.groups`.
3. **goalscorers parsed as 8 columns** including `minute` (a typed row exposes `minute`, `own_goal`,
   `penalty`).
4. **Neutral flags correct.** All Mexico (Group A), Canada (Group B), United States (Group D) *home* group
   games have `Match.neutral == False`; every other group match has `neutral == True`. A mismatch raises
   rather than silently corrects.
5. **Odds credit counter + budget guard work.** `OddsBudget.cost(markets=2, regions=1) == 2`; a call that
   would push cumulative spend past `ODDS_BUDGET_CREDITS` raises `OddsBudgetExceededError` and performs **no**
   HTTP request; `remaining` decrements by exactly `markets×regions` on a successful (replayed) fetch; a
   historical-endpoint request is refused under the free key.
6. **No correct-score request.** No code path adds a correct-score / exact-score market to an odds request
   (assert the request param set ⊆ the allowed `MarketKey` set, excluding any exact-score key).
7. **Squads → Position.** `load_squads()` maps every parsed player's position string to a valid
   [`Position`](../03-data-contracts.md#1-enums-enumspy); each `Player.position_source ==
   Confidence.PROVISIONAL`; an unmappable position string raises `PositionMappingError` (no default-to-MID).
8. **Contract assembly.** `build_bundle()` returns a `DataBundle` whose `fixtures`/`odds`/`players` validate
   as the WP0 Pydantic models (frozen), team names resolved to `TeamRef` via the WP0 crosswalk; an unresolved
   team name raises (no silent drop).
9. **Idempotency.** Two consecutive `fetch` calls with identical `(source, params, as_of)` produce identical
   parquet bytes and, for odds, **one** credit charge (second is a cache hit, zero credits).

---

## 6. Suggested validation / tests (recorded fixtures)

- **Fixtures (`tests/fixtures/`):** trimmed real captures committed to the repo:
  - `martj42/results.head.csv` (a few hundred rows incl. a slice of WC2026 NA-scored draw + at least one
    host home game per host) and `goalscorers.head.csv`, `shootouts.head.csv`, `former_names.csv`.
  - `odds/soccer_fifa_world_cup.sample.json` — a real (or realistic) odds-API response for ~3 events with
    `h2h`,`totals`,`player_goal_scorer_anytime`; plus a 402/429 error body to test backoff.
  - `wikipedia/squads.sample.html` — the squads table fragment for ~2 teams (incl. one GK).
  - `elo/elo.head.csv` — a slice ending 2025-12-13.
  - `llm/crosswalk_response.json` — a canned OpenRouter chat-completion to replay `draft_player_crosswalk`
    without a key.
- **Offline test shape:** monkeypatch the loader's `fetch` (or the `httpx` transport via
  `httpx.MockTransport`) to read the fixture bytes; assert `normalize()` → exact contract objects; assert
  socket blocked. Cache tests use `tmp_path` as `CACHE_DIR`: miss→put→hit, fresh/stale via `CACHE_TTL_HOURS`,
  identical-bytes idempotency.
- **Budget test:** drive `OddsBudget` to the limit with replayed fetches; assert the over-budget call raises
  and the mock transport received no request for it.
- **NA/neutral tests:** assert exactly 72 group matches, 12 groups, the three host non-neutral cases, and zero
  NA rows in history.
- **Squads test:** assert position mapping incl. one of each class and that an injected bad position string
  raises `PositionMappingError`.
- **CI hint for the loop:** `uv run pytest packages/data -p no:cacheprovider` with `pytest-socket`'s
  `--disable-socket` is the gate; it must pass with no network.

---

## 7. Key OPEN decisions to research (per-package agent resolves)

- **LOCKED — sources & keys:** martj42 over `raw.githubusercontent.com` (CC0, no key); The Odds API
  `soccer_fifa_world_cup` / EU / free 500-credit tier; Wikipedia squads; Kaggle Elo (CC0). API-Football
  **dropped from MVP**. (See [research §3](../01-research-brief.md).)
- **LOCKED — no correct-score market; credit cost = markets×regions; historical endpoint = 10× (skip).**
- **LOCKED — NA filter, 8-col goalscorers, host non-neutral (MEX/CAN/USA), current-name team join.**
- **LOCKED-err — error hierarchy:** `DataError(scorito_contracts.errors.ScoritoError)` →
  `NetworkDisabledError`, `OddsBudgetExceededError`, `CacheMissError`, `PositionMappingError`,
  `TeamResolutionError`, `UpstreamSchemaError`. No silent failures.
- **OPEN-1 — cache file layout & key hashing.** Tradeoff: one parquet per source (simple, re-read whole) vs
  partitioned dataset (incremental, more moving parts). Default: per-source parquet + JSON sidecar meta;
  key = sha256 of canonical `(source, sorted params, as_of)`. Override if WP7 needs partitioned reads.
- **OPEN-2 — odds-API event ↔ martj42 match join.** No shared id. Tradeoff: deterministic (team-pair +
  kickoff-date) vs fuzzy (crosswalk + nearest kickoff). Default: deterministic on `frozenset({home,away})`
  - same UTC date; log unmatched. Risk: martj42 home/away orientation may differ from odds-API; key on the
  unordered pair, not on home/away.
- **OPEN-3 — kickoff times for `Match.kickoff_utc`.** martj42 has dates, not always reliable kickoff times.
  Tradeoff: take kickoff from `config/tournament_2026.yaml` (authored, stable) vs from the odds-API event
  (`commence_time`, present but only for matches that have odds yet). Default: `tournament_2026.yaml` is the
  source of truth for schedule/groups/hosts; odds-API `commence_time` only cross-checks. **Coordinate with
  WP0** (who owns `tournament_2026.yaml`).
- **OPEN-4 — player crosswalk build pipeline.** Tradeoff: pure fuzzy (rapidfuzz) vs LLM-assisted vs manual.
  Default: rapidfuzz first pass → `llm.py` (CHEAP) only for residual ambiguous names → human/agent review →
  WP0 commits `data/static/player_crosswalk.csv`. The committed file is the runtime source; `llm.py` is
  build-time scaffolding, never on the hot path. Spot-check positions (R8).
- **OPEN-5 — Elo 2026 extension.** Kaggle set ends 2025-12-13. Tradeoff: re-scrape an Elo source vs compute
  `pb.ratings.Elo` from martj42 results forward from the last Kaggle date. Default: compute-forward (no new
  dependency, deterministic from data we already cache). Mark Elo optional so its absence never blocks the
  bundle.
- **OPEN-6 — TTL / freshness per source.** martj42/Wikipedia/Elo: re-pullable within a daily TTL. **Odds:
  write-once, never auto-refetch** (cost). Late-deadline refresh is an *explicit* operator action with its own
  budget reservation, not a TTL expiry. Confirm the late-refresh policy with WP6/orchestration.
- **OPEN-7 — sync vs async loaders.** Default: async (`httpx.AsyncClient`) for all network loaders to match
  `llm.py` and the OpenRouter convention; CSV parse stays sync internally. Override if orchestration is
  simpler fully-sync.

---

## 8. MVP vs upside split

**MVP — must ship by 2026-06-11 (the group entry blocker):**

- `cache.py` (idempotent parquet + raw sidecar + `NETWORK_DISABLED` kill-switch).
- `martj42.py`: `load_fixture_draw()` (72 matches, NA filtered, neutral flags, 12 groups) +
  `load_history()` (for WP2 fallback / WP7).
- `odds.py`: `fetch_odds()` for `h2h`+`totals`+`player_goal_scorer_anytime`, EU region, with `OddsBudget`
  counter + hard guard, replayable from fixtures.
- `squads.py`: `load_squads()` → `Player` with `Position` mapping (`PROVISIONAL`).
- `service.build_bundle()` assembling `FixtureDraw` + `OddsSnapshot` + `Player` into `DataBundle`.
- Recorded fixtures + the full offline test suite (all §5 criteria).
- A **draft** player-crosswalk produced for WP0 (rapidfuzz + optional `llm.py`); WP0 commits the reviewed file.

**Upside / later:**

- `elo.py` 2026 extension + name crosswalk (history-fallback nicety; compute-forward default keeps WP2
  working without it).
- Late-deadline odds re-refresh with explicit budget reservation + closing-line capture (WP6 timing).
- `player_goal_scorer_anytime` enrichment beyond the basic pull (per-player anytime-scorer odds for WP4 xG
  priors).
- API-Football live lineups/injuries for the knockout rounds (re-evaluate after the group deadline).
- Partitioned cache dataset / historical-odds capture for richer WP7 backtests (gated on a paid odds key —
  the free historical endpoint is the 10× budget trap, deliberately out of scope for the deadline).
