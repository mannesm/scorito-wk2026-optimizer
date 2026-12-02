# $50 Budget — where to spend for maximum marginal value

> TL;DR: the **11 June group entry ships on $0** of *marginal* spend. ✅ **ACQUIRED 2026-06-09: The Odds API
> $30 / 20K-credit tier (paid).** This funds BOTH the calibration backtest (correctness anchor, now runnable
> *before* the deadline) and knockout live-polling — a single buy. **Remaining budget ≈ $20.** API-Football
> is deferred (free account + smoke-test; ~$19 only if knockouts need lineups). "API budget" here is data
> APIs; the overnight Claude Code agents run on your existing auth (separate).

## The group entry costs $0 (verified live 2026-06-09)

| Need | Source | Cost | Why free is enough |
|---|---|---|---|
| 72 fixtures + matchups + neutral flags | `martj42/international_results` (GitHub raw) | **$0** | CC0, no key, draw already present. |
| De-vigged 1X2 + O/U 2.5 for 72 matches | The Odds API **free** (500 credits/mo) | **$0** | One pull = `markets×regions` credits. h2h+totals, region `eu` = 2 credits/call. 72 matches in 1–2 batched `/odds` calls ≈ a handful of credits. A late-refresh pass = a few more. Far under 500. |
| Topscorer candidates | The Odds API `player_goal_scorer_anytime` (free) + Wikipedia squads | **$0** | Anytime-scorer odds for the goal model; Wikipedia for player→position. |
| Match model | `penaltyblog==1.11.0` + martj42 history (ρ, fallback) | **$0** | Pip wheel; CC0 data. |
| Runtime LLM (player crosswalk) | OpenRouter cheap (DeepSeek/Qwen) | **~$0.01–0.20** | A few hundred fuzzy-match disambiguations at cents/M-token. Effectively free. |

**Group-entry spend: ~$0.** (Round to <$1 for the OpenRouter crosswalk.)

## Where the $50 goes (revised 2026-06-09 after confirming the tiers)

✅ **ACQUIRED 2026-06-09 — The Odds API $30 / 20K-credit tier (paid; `ODDS_API_KEY` active).** This single
buy covers two things at once:
- **Calibration backtest (WP7, the correctness anchor):** computing the "does our model match the de-vigged
  *closing* market" baseline (RPS vs market) needs **historical** odds. The FREE tier *does* include
  historical *access*, but historical calls cost **10× credits** — 500 free credits can't fund a real
  WC2022/Euro walk-forward. 20K credits ÷ (~20 credits/snapshot) ≈ **1,000 snapshots** = plenty.
- **Knockout live polling:** the same 20K credits comfortably cover sharper multi-region capture across the
  5 KO rounds.
Fits the budget ($30 of $50). Get it whenever convenient — if you create it now, the overnight loop can run
the validation backtest **before** the group submission for extra confidence. The group entry does NOT
depend on it (it ships on free/live odds).

**API-Football — do NOT add funds now.** Group entry: not used at all ($0). Knockouts: the FREE tier
(100 req/day) is plenty of *volume* for targeted lineup/injury pulls (~16 fixtures/round); the only
uncertainty is whether free-tier *season gating* blocks `league=1 season=2026`, which couldn't be verified
(pricing page 403s). Resolve with a one-call smoke test on a free key (`teams?league=1&season=2026`); worst
case **$19 Pro, knockouts only, decided after 11 June.** ($30 + $19 = $49 ≤ $50 if both end up needed.)

## Explicitly NOT worth spending on
- Paid "no-vig"/sharp-odds vendors (SharpAPI etc.) — compute de-vig yourself from EU Pinnacle/Betfair (free).
- API-Football for the **group** stage — martj42 already has the fixtures free.
- Bayesian/Stan compute, FBref scraping infra — off the critical path; free if/when needed.

## Guardrails (so the budget can't be blown by accident)
- WP1's odds client has a **hard credit budget guard** (`OddsBudgetExceededError`) + a per-call
  `markets×regions` counter logged to `structlog`; the cache is **write-once** (never re-fetch a snapshot).
- The overnight agent loop is capped separately by `--max-budget-usd` per `-p` call + a Console workspace
  spend limit (see [08-devcontainer-and-harness](08-devcontainer-and-harness.md)) — that's *Claude* spend,
  distinct from the $50 data budget.

## One-line recommendation
**Spent: $30** (Odds API 20K tier, acquired) → funds the calibration backtest AND knockout polling.
**Remaining: ~$20.** Next possible spend = API-Football $19 Pro, knockouts only, *after* a free-tier
smoke-test confirms it's actually needed. Kaggle: not needed. The group entry itself relies on no paid call.
