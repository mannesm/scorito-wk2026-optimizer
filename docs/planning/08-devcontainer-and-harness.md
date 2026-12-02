# Devcontainer + Overnight Agent Harness — design

> Status: **PROVISIONAL** but the `.devcontainer/` files are created (the user asked for the container
> once scope was clear). Review the firewall allowlist before the first unattended run.
> Grounded in research §6 (all "LOCKED facts" from code.claude.com docs).

## Goal
A sandbox where the overnight loop can run **full-auto** (`plan→implement→test→review→commit`) with
`bypassPermissions`, bounded blast radius (network + spend), and a self-closing verification gate, until
the backtest/quality bar is met. See [ADR-0010](adr/ADR-0010-overnight-autonomy-sandbox.md).

> **Egress firewall = OPTIONAL, OFF by default** (decided 2026-06-09). The non-root container is the safety
> boundary; the firewall only adds egress allowlisting and risks stalling pulls (rotating CDN IPs). It's kept
> in the repo and re-enabled via the commented keys in `devcontainer.json`. See [ADR-0010](adr/ADR-0010-overnight-autonomy-sandbox.md).

## The container files (in `.devcontainer/`)
- **`devcontainer.json`** — non-root `vscode` user (base:ubuntu's default uid-1000 user; this is what makes
  `--dangerously-skip-permissions` usable), the **node** + **claude-code** dev-container features, named volume
  for `/home/vscode/.claude` (persists auth/history), containerEnv for memory + config dir,
  `postCreateCommand: uv sync`. *(Firewall keys are commented out — opt-in.)*
- **`Dockerfile`** — `mcr.microsoft.com/devcontainers/base:ubuntu` + Python 3.13 + `uv` + git/`gh` +
  `iptables`/`ipset`/`dnsutils` + a sudoers entry so `node` can run only the firewall script (left in so the
  firewall is one-line re-enableable; unused while off).
- **`init-firewall.sh`** (optional) — default-deny egress (`iptables -P OUTPUT DROP`) + an ipset allowlist
  **widened to the data domains** this project needs (see below), then a self-test (a non-allowlisted host
  must fail; an allowlisted one must succeed). Only runs if you re-enable it in `devcontainer.json`.

### Firewall allowlist (widened — the key project-specific change)
Anthropic defaults: `registry.npmjs.org`, `api.anthropic.com`, `sentry.io`, `statsig*`, VS Code domains,
GitHub IP ranges (from `api.github.com/meta`), DNS, SSH, localhost, host subnet. **Added for this project:**
`api.the-odds-api.com`, `the-odds-api.com`, `raw.githubusercontent.com`, `github.com`, `objects.githubusercontent.com`,
`en.wikipedia.org` + `upload.wikimedia.org`, `openrouter.ai`, `pypi.org` + `files.pythonhosted.org`,
`v3.football.api-sports.io` (API-Football, knockouts only), `fbref.com`, `www.kaggle.com` (only if pulling Elo via Kaggle).
> Caveat: CDN-backed domains resolve to rotating IPs; the script resolves at startup (fine for one overnight
> run). If a pull starts failing mid-run, re-run `sudo /usr/local/bin/init-firewall.sh`. The odds cache is
> write-once, so re-resolution rarely matters after the first successful pull.

## The self-verifying loop (harness)
Lives in `.claude/` (committed, repo-scoped):
- **`.claude/skills/ship-entry/SKILL.md`** — the repeatable workflow: pick the next unbuilt WP from the
  dependency graph → plan → implement in a worktree → `uv run pytest` + `ruff` + `pyright` → `scorito
  backtest --gate` (for modeling WPs) → adversarial review subagent over the diff → commit → next.
- **`.claude/skills/penaltyblog/SKILL.md`** — dropped in so agents have the penaltyblog API in context
  (per the original brief).
- **`.claude/agents/quant-reviewer.md`** — fresh-context reviewer (sees only the diff + the WP acceptance
  criteria), flags only correctness/requirement gaps.
- **`.claude/settings.json`** — hooks:
  - **Stop hook** → runs `scorito backtest --gate && uv run pytest -q` and blocks the turn from ending
    until it passes (Claude Code overrides after 8 consecutive blocks — a safety valve).
  - **PreToolUse(Bash)** → rewrites `pytest`/`uv run pytest` to show only failures (keeps context/cost down).
- **`scripts/overnight.sh`** — the runner: a loop of scoped `claude -p` invocations (Anthropic fan-out
  pattern), one per WP/worktree, **each with `--max-turns N --max-budget-usd X`**, teeing
  `--output-format stream-json --verbose` to `docs/runs/loop/<wp>-<ts>.log` and capturing the final
  `--output-format json` (has `total_cost_usd`). Cleans up `-p`+`--worktree` worktrees with `git worktree remove`.

## Cost / runaway controls (layered)
1. Per-call `--max-turns` + `--max-budget-usd` (hard $ cap; print mode). Always set both.
2. Console workspace spend limit + rate limit on the auto-created "Claude Code" workspace (backstop).
3. Build + review agents run on **Opus** (subscription capacity is sufficient; verified in prior unattended runs).
4. The Stop-hook gate prevents endless "looks done" loops; the adversarial reviewer prevents shipping wrong work.
### Auth for the overnight run — DECIDED: Max subscription + Opus + retry
`claude -p` is Claude Code headless — same agent + auth as interactive. It uses the **Max subscription login by
default** (no API key needed). **Decision (2026-06-09):** run on the **subscription with Opus** — prior
unattended interactive-mode runs on this tier have not hit issues — and handle transient API errors with a
**retry-with-backoff** wrapper in `overnight.sh` (`RETRIES=4`, exponential 15s→…) rather than switching billing.

Facts to keep in mind (verified against code.claude.com/docs):
- `--max-budget-usd` is **ignored on a subscription** (no per-token billing). The run is bounded by
  `--max-turns` × `MAX_ITERS`. `overnight.sh` only adds `--max-budget-usd` if `ANTHROPIC_API_KEY` happens to be set.
- Before **2026-06-15**, headless draws from your *interactive* limits (shared with manual use); from 2026-06-15
  Max 20× gets a separate $200/mo Agent SDK credit. The deadline is the 11th, so we're in the shared-limit window —
  the retry/backoff absorbs any transient throttling. (R-SUBSCRIPTION-CREDIT)
- Optional fallback: set `ANTHROPIC_API_KEY` + a Console workspace spend limit to get a hard $ cap; not needed by default.

## Audit / morning review
JSONL transcripts at `~/.claude/projects/<project>/<session>.jsonl` (persisted via the named volume) +
per-task logs + dated entry snapshots in `docs/runs/`. Name sessions (`claude -n`) so they're resumable
(`claude --resume <id>`).

## Open decisions (for the harness implementation agent)
- **OPEN:** loop driver = bash `claude -p` fan-out (provisional, matches docs) vs Agent SDK (Python) vs
  experimental agent-teams (`CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1`, ~7×). 
- **OPEN:** `bypassPermissions` (max throughput) vs `--permission-mode auto` (keeps the server safety
  classifier, but aborts `-p` after repeated blocks). Provisional: `auto` for modeling WPs, `bypass` for
  mechanical scaffolding — both only inside the firewalled container.
- **LOCKED:** non-root user + firewall + per-call caps + Stop-hook gate + adversarial review.
