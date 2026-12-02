# API Keys & Secrets — what to provision (set early)

> All via env in `.env` (gitignored); see [`.env.example`](../../.env.example). Never commit keys.
> Loaded by `scorito_contracts.settings`. The overnight **coding** agents use your existing Claude Code
> auth — no Anthropic key needed in `.env`.

## Required for the group entry — ✅ SET (2026-06-09)

| Key | Env var | Where | Status | Unlocks |
|---|---|---|---|---|
| **The Odds API** | `ODDS_API_KEY` | the-odds-api.com | ✅ **Paid 20K tier (acquired)** | de-vigged 1X2 + O/U 2.5 for the 72 matches + anytime-goalscorer odds + **historical** (WP7 backtest). Core of `match_model`/`topscorers`. |
| **OpenRouter** | `LLM_API_KEY` (+ `LLM_BASE_URL=https://openrouter.ai/api`) | shared | ✅ **set** | cheap DeepSeek/Qwen for the player-name crosswalk. ~$0. |

That's it for 11 June. martj42 fixtures/history (CC0), Wikipedia squads, and `penaltyblog` need **no key**.
**Kaggle: optional upside** — the MVP derives Elo from martj42 via `penaltyblog` (no key). Add a Kaggle key
later *only if* the WP7 backtest shows the eloratings.net Elo dataset improves results over the derived Elo.

## Optional — knockouts only (decide after the deadline; see [06-budget](06-budget-spend.md))

| Key | Env var | Tier | When it's worth it |
|---|---|---|---|
| **API-Football** | `API_FOOTBALL_KEY` | Free 100/day, or Pro $19/mo | Live confirmed XI (20–40 min pre-kickoff) + injuries for KO topscorer picks (the "no replacement" rule makes late info valuable). |
| **The Odds API paid** | `ODDS_API_KEY` (same) | $30/20k cr | Frequent multi-region/market polling across the 5 KO rounds. Free tier likely still fine. |
| **Kaggle** | `KAGGLE_USERNAME`/`KAGGLE_KEY` | Free | **Optional upside.** MVP derives Elo via `penaltyblog` (no key). Add only if the backtest shows the eloratings.net Elo dataset beats the derived Elo. |

## Provisioning checklist
1. **TODO (you):** Create the Scorito account / register for the WK 2026 pool **now** — pool-rank ties break
   by earliest registration (verified rule), and you need the live game to confirm per-round KO deadlines.
2. ✅ The Odds API key set (`ODDS_API_KEY`, paid 20K tier).
3. ✅ OpenRouter key set (`LLM_API_KEY`; base URL defaulted).
4. (Deferred) API-Football key for the knockouts — make a **free** account later and smoke-test
   `teams?league=1&season=2026`; add the **$19 Pro** funds only if free is season-gated/insufficient.

## Secret hygiene
- `.env` is gitignored; `.worktreeinclude` copies it into agent worktrees (not committed).
- The devcontainer firewall allowlists exactly these services' domains (see
  [08-devcontainer-and-harness](08-devcontainer-and-harness.md)); anything else is blocked by default.
- Do NOT mount host `~/.ssh` or cloud creds into the container (research §6 guidance).
- The odds client enforces `ODDS_API_CREDIT_BUDGET` (default 400) so an agent can't burn the quota.
