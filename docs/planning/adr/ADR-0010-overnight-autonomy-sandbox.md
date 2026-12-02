# ADR-0010 — Overnight autonomy via a sandboxed, self-verifying loop

**Status:** Proposed

**Context:** The user wants a full-auto overnight loop (plan→implement→test→review→commit) until a quality
bar is met. `--dangerously-skip-permissions`/`bypassPermissions` is only safe in an isolated, non-root,
network-restricted container; runaway token/$ spend and unsafe actions must be bounded.

**Decision:** Run the loop inside the official Claude Code devcontainer; the **non-root `node` container is the
safety boundary**. Auth = **Max subscription + Opus** with retry-with-backoff for transient API errors (no API
key). Bounded by `--max-turns` × iteration count (`--max-budget-usd` is subscription-ignored; added only if an
API key is set). Self-closing: each iteration runs ruff + pytest + (`scorito backtest --gate` once it exists)
via `scripts/gate.sh`, with an adversarial `quant-reviewer` subagent over each diff. State auditable via JSONL
transcripts + per-iter logs in `docs/runs/`.

**Egress firewall = OPTIONAL hardening, OFF by default** (amended 2026-06-09). Container isolation +
not-mounting-host-secrets + rotatable keys are the primary protections; the firewall only adds egress
allowlisting (key-exfil defense vs prompt-injection from scraped pages — low risk for our reputable sources)
and carries a real cost (rotating CDN IPs can stall a pull mid-run). `init-firewall.sh` is kept; re-enable via
the commented keys in `devcontainer.json` for a higher-assurance run.

**Consequences:** Maximum unattended progress with host-level isolation and full auditability, minimal setup
friction. Trade-off: without the firewall, a (low-probability) prompt-injection could in principle reach the
network with the in-container `.env` keys — mitigated by using cheap, rotatable keys and revoking after.

**Alternatives:** `auto` permission mode (safer but aborts `-p` on repeated blocks); API key + Console spend
limit (hard $ cap; not needed on the subscription); firewall on by default (more defensive, more friction);
run on host (unsafe for bypass mode). See [08-devcontainer-and-harness](../08-devcontainer-and-harness.md).
