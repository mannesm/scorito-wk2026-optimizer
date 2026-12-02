---
name: ship-entry
description: The overnight build loop for wc-scorito-ai — orient, build ONE work package to spec, test, adversarially review, commit. Use when building/advancing the Scorito optimizer per docs/planning.
disable-model-invocation: true
---

# ship-entry — build the Scorito WK2026 optimizer, one work package at a time

Goal: advance the repo toward a submittable group entry by building the **next** work package to its spec.

## Steps
1. **Orient.** Read `CLAUDE.md`, `docs/planning/04-dependency-graph.md` (build order), and the target WP spec
   in `docs/planning/work-packages/`. Skim `docs/planning/01-research-brief.md` + `03-data-contracts.md`.
2. **Pick the next unbuilt package** (WP0 first; respect `depends_on`). Interface-first: WP3/4/5 may build
   against a fixture `ScoreGrid` before WP2 merges. Use a git worktree if working in parallel.
3. **Plan briefly** — which files, which contracts (by name) from `03-data-contracts.md`.
4. **Implement to the WP spec.** Follow house conventions (CLAUDE.md). NEVER hardcode scoring constants —
   read `config/scoring_rules.yaml`. Market-anchored λ/μ; history is fallback only; ρ fixed globally. No silent failures.
5. **Verify:** `uv run pytest packages/<name>` + `uv run ruff check .` + pyright green. For modeling WPs,
   `uv run scorito backtest --gate` once WP7 exists.
6. **Adversarial review:** dispatch the `quant-reviewer` agent over the diff (fresh context, sees only the
   diff + the WP acceptance criteria). Fix real correctness/requirement gaps it finds.
7. **Commit** (atomic, descriptive), then stop. The runner advances to the next WP.

## Guardrails
- ONE WP per iteration — don't half-build many.
- New contract field needed? Update `packages/contracts` (WP0) + bump `CONTRACTS_VERSION`; don't fork types locally.
- Capture predicted probabilities + the entry hash to `docs/runs/` for reproducibility.
- Stay within `--max-budget-usd`. If blocked, write the blocker to `docs/runs/loop/` and stop cleanly.
- The MVP critical path is WP0→WP1+WP2→WP3+WP4→WP6→WP8. WP5/WP7/contrarian = upside; don't let them block.
