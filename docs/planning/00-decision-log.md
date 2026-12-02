# Decision Log — wc-scorito-ai

> Captures decisions locked during the 2026-06-09 planning session. Everything marked
> **PROVISIONAL** is overridable by the per-package implementation/research agents.
> Everything marked **LOCKED** changes the repo structure or package boundaries and
> should not be reversed without re-planning.

## Session 0 — Planning (2026-06-09)

### Locked decisions (from clarifying Q&A)

| # | Decision | Choice | Consequence for structure |
|---|----------|--------|---------------------------|
| D1 | **Submission method** | Manual fill-sheet now; design output layer so a browser-automation adapter can bolt on later | No blocking submission package. `strategy` package emits a typed `Entry` + human-readable fill-sheet; an optional `submit` adapter is a later upside layer. |
| D2 | **Optimization objective** | Large public pool → maximize **P(win)** via field simulation + ownership/contrarian leverage; E[points] core is the MVP fallback | `strategy` package is first-class and needs a second Monte Carlo over the opponent field + an ownership model. E[points] path must stand alone for the MVP. |
| D3 | **Overnight autonomy** | Full-auto loop (plan→implement→test→review→commit) in a sandboxed devcontainer with a network allowlist; no human approval until the backtest/accuracy bar is met | Repo needs an `orchestration/` harness + `.devcontainer/` + a measurable acceptance gate (the backtest harness) the loop can check itself against. |
| D4 | **Keys / budget** | The Odds API + API-Football (paid, ~$50). OpenRouter for cheap runtime LLM (DeepSeek/Qwen). Claude Code already authed for the coding agents. | Two paid data keys gate `calibration` (odds) and `topscorers` (players). Runtime LLM is provider-agnostic via OpenRouter. Each data package needs a degradation path for empty/rate-limited APIs. |

### House conventions adopted

These are **LOCKED** because the overnight agents must produce consistent code:

- **Tooling:** `uv` + Python ≥ 3.13, `ruff`, `pytest` + `pytest-asyncio`, `mypy`/pyright.
- **Layout:** monorepo `packages/<name>/` with per-package `__init__/interface/config/service/types/schemas/errors/dependencies`.
- **Config:** `pydantic-settings` `BaseSettings` + `@lru_cache get_settings()`, `.env`, `extra="ignore"`.
- **LLM:** `httpx.AsyncClient` against OpenAI-compatible OpenRouter; env `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_PROVIDER_NAME` / `LLM_DEFAULT_HEADERS`; capability profiles CHEAP(DeepSeek/Qwen)/AGENTIC/REASONING/VISION; CHEAP is the default.
- **Resilience:** exponential backoff + jitter, honor `Retry-After`, custom exception hierarchy, no silent failures.
- **Observability:** `structlog` JSON, trace_id threading, optional Prometheus `*_total`/`*_seconds` metrics.

### Provisional (default, overridable by implementation agents)

- Match model = penaltyblog bivariate Poisson / Dixon-Coles (validate API + neutral-venue + time-decay support first).
- History = `martj42/international_results` GitHub repo (no Kaggle key needed if true).
- Odds = The Odds API `soccer_fifa_world_cup` (validate 2026 coverage + correct-score availability).
- Players = API-Football `league=1, season=2026` (validate population + lineup latency), FBref/Understat as supplement.
- Monte Carlo for the 2026 format (48 teams / 12 groups of 4 / top-2 + 8 best thirds → R32). Get the best-thirds rule exact.

### Resolved during the session

- ✅ **Exact Scorito scoring numbers** — RESOLVED 2026-06-09: user pasted the in-app rules. Full
  verified objective in [`config/scoring_rules.yaml`](../../config/scoring_rules.yaml); summary in
  [01-research-brief §1](01-research-brief.md). Match exact/toto = 45·r / 30·r; topscorer/goal
  32·r/16·r/8·r (DEF=GK/MID/ATT); 6 group topscorers + 4 per KO; standings 25/pos max 100; champion 250;
  non-stacking; no closeness/GD/progression bonus. Risk R1 → resolved.
- ✅ **Predicted-group-standings tiebreaker order** — RESOLVED (verified in-app): H2H pts → H2H GD →
  H2H goals → re-apply → overall GD → overall goals → FIFA ranking. Settles the WC2026 group tiebreaker
  for WP2/WP5 standings too (matches FIFA's H2H-first order).
- ✅ **Pool size + prize structure** — RESOLVED via research: 1M+ tiered top-N national pool (650k WK2022,
  1.1M EK2024) + private subleagues. See [01 §5](01-research-brief.md); objective nuance in risk R-OBJ.
- ✅ **Correct-score odds** — RESOLVED: The Odds API has NO correct-score market → model scorelines from
  de-vigged 1X2 + O/U 2.5 (a fixed-ρ Dixon-Coles score grid). Not a blocker.
- ✅ **Data-API budget** — RESOLVED 2026-06-09: **The Odds API $30 / 20K-credit tier acquired**
  (`ODDS_API_KEY` set) → the WP7 vs-market backtest is now funded and runnable *before* the deadline, plus
  knockout-polling headroom. ~$20 reserve remains. **API-Football funds deferred** ($19 Pro, knockouts only,
  pending a free-tier `league=1 season=2026` smoke test). **Kaggle key optional upside** — MVP derives Elo via
  `penaltyblog` (no key; martj42/openfootball are key-free); add the Kaggle eloratings.net dataset only if the
  WP7 backtest shows it improves results. `LLM_API_KEY` (OpenRouter) also set.

- ✅ **Objective (R-OBJ)** — RESOLVED 2026-06-09: target is the **1M+ national pool** → optimize
  **expected rank / top-N prize EV with mild contrarian leverage** (not literal P(1st)). WP6 default objective
  = `expected_rank`; aggressive contrarian reserved for a small subleague if one is added later. See
  [ADR-0009](adr/ADR-0009-swappable-objective.md).
- ✅ **Overnight-loop auth** — DECIDED 2026-06-09: run on the **Max subscription with Opus** (no API key;
  prior unattended runs on this tier were fine), with a **retry-with-backoff** wrapper for transient API errors.
  Bounded by `--max-turns` × iterations (`--max-budget-usd` is subscription-ignored). API key + Console spend
  limit remains an optional fallback. See [08-devcontainer-and-harness](08-devcontainer-and-harness.md).

### Still open (does not block repo structure)

- Exact FIFA Annex C "8 best thirds" bracket-slotting table (needed only for the knockout tournament sim,
  WP5 — not for the 11 June group entry). Group *tiebreaker order* is resolved (above).
- (none blocking) — overnight-loop auth decided (Max subscription + Opus + retry).
