# WP8 — Orchestration (scorito_orchestration)

**Tier:** mvp (thin wiring) + harness · **Deadline relevance:** the `build-entry` pipeline must run end-to-end before 2026-06-11; the overnight-loop harness is what builds everything else · **Depends on:** WP0–WP7 (wires them); the devcontainer (see [08-devcontainer-and-harness](../08-devcontainer-and-harness.md))

## 1. Scope — does / does NOT

- **Does:** own the CLI + the end-to-end pipeline that turns raw data into a submittable `Entry`; own the
  reproducibility snapshot (hash + timestamp + committed predicted probabilities); own the overnight
  self-verifying agent loop (skill + hooks + runner script).
- **Does NOT:** contain modeling/decision logic (that's WP2–WP6) or define contracts (WP0). It is thin glue.

## 2. Inputs / Outputs

- **Consumes:** every package's public service + the contracts (`FixtureDraw`, `ScoreGrid`, `Entry`, `ScoringRules`).
- **Produces:** `Entry` (persisted), a fill-sheet + sanity panel (via WP6), a dated audit snapshot in
  `docs/runs/<ts>/`, and the overnight-loop logs in `docs/runs/loop/`.

## 3. Public interface (CLI)

```
scorito build-entry --phase GROUP [--objective ev_points|p_win|expected_rank] [--strict-rules]
scorito refresh      --phase GROUP        # late-refresh: re-pull odds, recompute, diff vs last
scorito backtest     [--dataset WC2022 ...] [--gate]   # the pass/fail gate (WP7) for the Stop hook
scorito reproduce    --entry <hash>       # re-emit/verify a past entry from its snapshot
```

- `pipeline.py`: `build_entry(phase, objective, strict_rules) -> Entry` = ingest(WP1) → grids(WP2) →
  {scorelines(WP3), topscorers(WP4)} → champion(WP5 or market fallback) → assemble+output(WP6).
- `reproduce.py`: `snapshot(entry, grids, rules) -> path`; `entry_hash` = sha256 of canonical JSON.

## 4. Key implementation notes

- `--strict-rules` makes the pipeline call `ScoringRules.assert_verified(used_fields)` and **refuse to run**
  if the objective depends on a `provisional` value (R1). Default: warn-and-continue (so the loop can build
  a provisional entry now) but the **final submission run uses `--strict-rules`** once the user pastes rules.
- Pipeline is **idempotent + cached**: re-runs reuse the parquet odds cache; only `refresh` re-pulls.
- Champion fallback chain: WP5 MC P(champion) → if WP5 absent, market futures (de-vig outright odds) →
  surfaced in the sanity panel either way.
- The overnight loop driver: a bash runner doing `claude -p` invocations per work package (Anthropic
  fan-out pattern) with `--max-turns` + `--max-budget-usd` on every call, each in its own worktree, each
  gated by the Stop hook on `scorito backtest --gate` + `pytest`/`ruff`/`pyright`. See
  [08-devcontainer-and-harness](../08-devcontainer-and-harness.md) for the loop, hooks, and caps.

## 5. Acceptance criteria

- `scorito build-entry --phase GROUP` produces a contracts-valid `Entry` with 72 scorelines + a topscorer
  slate + a champion, and writes a snapshot whose `entry_hash` re-verifies via `scorito reproduce`.
- `scorito backtest --gate` exits 0/1 deterministically (used by the Stop hook).
- A full run is reproducible: same inputs + same `scoring_rules_digest` → identical `entry_hash`.

## 6. Suggested validation / tests

- End-to-end smoke on recorded fixtures (no network): fixed odds snapshot → deterministic `Entry`.
- Snapshot round-trip: `reproduce` reconstructs the fill-sheet byte-identically.
- Loop dry-run: the runner against a trivial task verifies caps + Stop-hook gate fire correctly.

## 7. Key OPEN decisions to research

- **OPEN:** loop driver = bash `claude -p` fan-out vs the Agent SDK (Python) vs experimental agent-teams
  (`CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1`, ~7× cost). Tradeoff: SDK gives richer control/cost telemetry;
  bash is simplest and matches Anthropic's documented pattern. **Provisional: bash fan-out + Stop-hook gate.**
- **OPEN:** subscription Agent-SDK credit (from 2026-06-15) vs API key + Console spend limit for all-night runs.
- **OPEN:** how aggressively to parallelize (worktree count) vs token cost overnight.
- **LOCKED:** caps on every `-p` call (`--max-turns`, `--max-budget-usd`); self-verifying check = `scorito backtest`.

## 8. MVP vs upside split

- **MVP (by 11 June):** `build-entry` + `refresh` + `reproduce` for the GROUP phase; minimal CLI.
- **Upside:** the full overnight self-improving loop, per-phase knockout automation, the late-refresh cron.
