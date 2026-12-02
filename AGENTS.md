# AGENTS.md — wc-scorito-ai

Read this, then the planning docs in `docs/planning/` (start with `01-research-brief.md` and
`03-data-contracts.md`). This file is the operating manual for agents building this repo.

## What we're building
A market-anchored expected-points optimizer for the Scorito WK 2026 pool. The edge is the DECISION layer
(EV under the verified scoring rules + optional contrarian leverage), NOT beating the bookmaker on goals.

## Non-negotiables
- **Objective = data.** All scoring constants come from `config/scoring_rules.yaml` (now `verified`).
  NEVER hardcode points/multipliers/counts. The optimizer runs `--strict-rules` and refuses to run on any
  `provisional` value it depends on. (ADR-0005)
- **λ/μ source of truth = de-vigged market odds**, inverted per match. The history-trained penaltyblog
  model is a FALLBACK only (marketless matches + estimating ρ). Don't blend by default. (ADR-0003)
- **Fixed global ρ** (~−0.13); never free ρ per match (under-identified). (ADR-0008)
- **Multiplicative de-vig** only. (ADR-0004)
- **No silent failures.** Raise typed errors (`ScoritoError` hierarchy). Validate at boundaries.
- **Idempotent cached ingest.** All network in `scorito_data`; cache raw → parquet; odds cache is
  write-once (don't re-burn credits). Modeling/decision packages are offline + deterministic. (ADR-0006)

## House conventions
- `uv` + Python 3.13. Packages at `packages/<name>/src/scorito_<name>/` with
  `__init__/interface/config/service/types/schemas/errors/dependencies`.
- `pydantic-settings` `BaseSettings` + `@lru_cache get_settings()`, `.env`.
- Runtime LLM via `httpx` OpenAI-compatible OpenRouter client, CHEAP profile (DeepSeek/Qwen),
  env `LLM_API_KEY`/`LLM_BASE_URL`. (ADR-0007)
- `structlog` (JSON), trace ids. `pytest` + `pytest-asyncio`, `tests/` mirrors source. `ruff` + `pyright`.

## Build order (see docs/planning/04-dependency-graph.md)
WP0 contracts (blocker) → WP1 data + WP2 match_model → WP3 scorelines + WP4 topscorers (parallel) →
WP6 strategy → WP8 orchestration. WP5 tournament, WP7 backtest, WP6 contrarian = upside (don't block 11 June).
Build WP3/4/5 against a fixture `ScoreGrid` (interface-first) before WP2 is merged.

## Commands
```bash
uv sync
uv run pytest packages/<name>        # per-package tests
scorito build-entry --phase GROUP --strict-rules
scorito refresh --phase GROUP        # late-refresh odds, recompute, diff
scorito backtest --gate              # the pass/fail gate the loop checks
```

## Definition of done (per package)
`uv run pytest packages/<name>` green + `ruff` clean + `pyright` clean + the WP spec's acceptance criteria
met + (for modeling WPs) `scorito backtest --gate` passes + adversarial review subagent finds no
correctness/requirement gaps. Then commit. Use git worktrees for parallel work; clean them up after merge.

## Overnight loop guardrails
Run inside the devcontainer only, on the **Max subscription with Opus** (no API key; transient API errors are
retried with backoff in `scripts/overnight.sh`). Bounded by `--max-turns` × iteration count
(`--max-budget-usd` only applies if an API key is set). Each iteration is gated by `scripts/gate.sh`
(ruff + pytest, plus `scorito backtest --gate` once it exists). Firewall is default-deny (allowlist in
`.devcontainer/`). Don't mount host secrets. Audit logs + dated entry snapshots go to `docs/runs/`. (ADR-0010)

## Correctness watch-list (verified-rules era)
- Group standings (25/pos, max 100) are DERIVED from scoreline picks via the verified tiebreaker order
  (H2H first) — optimize scorelines JOINTLY with their implied table (WP3), not match-by-match.
- Topscorer EV is dominated by the 4:2:1 position multiplier — guard against degenerate picks (require a
  real `E[goals]` floor; positions carry a confidence flag; spot-check the top ~30). (R8)
- Host games (MEX/CAN/USA) are non-neutral; everything else neutral. Assert this in tests.
- Time zones: deadline 21:00 CEST; assert deadline > now before submitting.
- Weather/altitude are market-priced — do NOT model in the core. (ADR-0011)
