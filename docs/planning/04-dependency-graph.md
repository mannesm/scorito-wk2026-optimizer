# Dependency Graph, Critical Path & Parallel-Execution Plan

> Deadline: **group entry 2026-06-11 21:00 CET**. Today 2026-06-09. Knockout rounds have later
> per-round deadlines. Layering principle: **WP1+WP2+WP3+WP4 (+thin WP6) = MVP**; WP0 is the
> blocker that gates everything; WP5/WP7 and the WP6 contrarian layer are upside that plug in
> without blocking submission.

## Dependency DAG

```
                         ┌─────────────────────────────────────────────┐
                         │  WP0 contracts (FOUNDATION / hard blocker)    │
                         │  types · scoring_rules.yaml · crosswalks      │
                         └───────┬───────────────┬───────────────┬──────┘
                                 │               │               │
                 ┌───────────────▼──┐     ┌──────▼───────┐  (imported by ALL)
                 │  WP1 data        │     │  static      │
                 │  ingest+cache    │     │  crosswalks  │
                 └───────┬──────────┘     └──────────────┘
                         │ FixtureDraw, OddsSnapshot, Player
            ┌────────────▼─────────────┐
            │  WP2 match_model         │  ScoreGrid (market primary / history fallback)
            │  de-vig→invert→grid      │  + group-standings probabilities
            └──┬──────────┬─────────┬──┘
     ScoreGrid│          │ScoreGrid │ScoreGrid (all matches)
        ┌──────▼───┐ ┌────▼─────┐ ┌─▼───────────────┐
        │WP3 score │ │WP4 top-  │ │WP5 tournament    │  P(champion),P(reach phase)
        │lines     │ │scorers   │ │MC (UPSIDE)       │  (champion → market futures fallback)
        └────┬─────┘ └────┬─────┘ └────────┬─────────┘
             │ ScorelinePick│TopscorerPick  │ChampionPick
             └──────────────┴───────┬───────┘
                                     ▼
                         ┌───────────────────────────┐
                         │ WP6 strategy              │  Entry + fill-sheet + sanity panel
                         │ objective selector (R3)   │  ev_points(core) | p_win(upside)
                         │ field/ownership sim (R-OBJ)│  SubmissionAdapter (manual now)
                         └─────────────┬─────────────┘
                                       ▼
                         ┌───────────────────────────┐
                         │ WP8 orchestration         │  CLI: build-entry / refresh / backtest
                         │ pipeline · reproduce(hash) │  overnight runner
                         └───────────────────────────┘

   WP7 backtest ── consumes WP2 (+WP3/4/6) ── produces the pass/fail GATE the overnight loop checks.
   (validation; mostly post-deadline, but the gate scaffold is needed before the loop runs)
```

## Critical path to the 11 June group entry (do in order)

| Step | WP | Blocking? | Notes |
|---|---|---|---|
| 1 | WP0 | **YES** | Contracts + `scoring_rules.yaml` (provisional) + team crosswalk. Nothing compiles without it. |
| 2 | WP1 (martj42 + odds + squads) | **YES** | Load 72 matchups + neutral flags; pull live de-vigged odds; squad positions. |
| 3 | WP2 (market path only) | **YES** | de-vig → invert → grid. History fallback NOT on the critical path. |
| 4 | WP3 + WP4 | **YES** | 72 scorelines + topscorer slate. Run in parallel (both depend only on WP2 grids + WP0 rules). |
| 5 | WP6 (ev_points core + fill-sheet) | **YES** | Assemble Entry, champion = market favorite, emit fill-sheet. |
| 6 | WP8 (pipeline + reproduce) | **YES** | `scorito build-entry` wires 1→6; hash+timestamp the entry. |
| 7 | **User pastes verified rules** | **YES (correctness)** | Flip `scoring_rules.yaml` to `verified`, re-run (instant). |
| — | WP5, WP7, WP6 contrarian | NO | Upside; land after the group entry exists. |

**Off the critical path entirely (per research):** historical-odds backtest, API-Football,
Bayesian/Stan, parametric bootstrap, FIFA Annex C fidelity. Knockout topscorer/match picks are
**deliberately deferred** to each round's own deadline.

## Graceful-degradation ladder (always have a submittable entry)

- **Tier 0 (panic):** market-favorite scoreline per match (de-vig 1X2 → most-likely-result low score) +
  market-favorite champion + odds-ranked attackers. Beats a blank/random entry.
- **Tier 1 (MVP target):** WP2→WP3 true-EV scorelines + WP4 position-weighted topscorers + WP6 fill-sheet.
- **Tier 2 (if time):** standings-coupling in WP3, set-piece/penalty DEF/MID surfacing in WP4.
- **Tier 3 (post-deadline):** WP5 champion via MC, WP6 contrarian/field sim, WP7 calibration, history fallback.

## Parallel-execution plan (git worktrees, for the overnight loop)

**Wave A (sequential, fast — one session):** WP0. Everything imports it, so it must land and be
stable first. Commit to `main`. *Owner: integration lead (you or the orchestrator).*

**Wave B (parallel, after WP0 merged):** one worktree per package.

- `worktree-wp1-data`, `worktree-wp2-match-model` — start immediately (WP2's market path can be built
  against a recorded odds fixture before WP1 is fully done; they sync on the `OddsSnapshot` contract).
- `worktree-wp7-backtest` — can scaffold the gate against WP0 + fixtures in parallel.

**Wave C (parallel, after WP2's `ScoreGrid` is stable):**

- `worktree-wp3-scorelines`, `worktree-wp4-topscorers`, `worktree-wp5-tournament` — all depend only on
  the `MatchProbabilityProvider`/`ScoreGrid` interface, so they can be built against a **fixture grid**
  even before WP2 is merged (interface-first). This is the big parallelism win.

**Wave D (after WP3/4/5):** `worktree-wp6-strategy`, then `worktree-wp8-orchestration` wires it all.

### Worktree mechanics (from research §6)

- Use built-in `claude --worktree <name>` (branch `worktree-<name>` off `main`) or subagent
  `isolation: worktree`. Add `.claude/worktrees/` to `.gitignore`. Use `.worktreeinclude` to copy `.env`
  - `data/cache/` references into each worktree so agents don't re-pull odds (and re-burn credits).
- **No shared external state collisions:** packages are pure-compute over cached parquet, so no DB/port
  contention. The one shared mutable is the odds cache — make it **read-only in worktrees** (pull once on
  `main`, copy via `.worktreeinclude`); only the integration lead refreshes it.
- `-p` + `--worktree` worktrees are NOT auto-cleaned — the runner must `git worktree remove` after merge.

### Integration / merge strategy

- **Interface-first:** WP0 contracts are frozen for a wave; any package needing a new contract field
  files it in its spec's "contract additions" and the **integration lead** applies it to WP0 + bumps a
  `CONTRACTS_VERSION`, then rebases dependents. Avoids parallel agents diverging the shared surface.
- **Merge gate:** each package PR must pass `uv run pytest packages/<name>` + `ruff` + `pyright` and the
  **`scorito backtest` gate** if it touches modeling (WP2/3/4/5). The overnight loop's Stop hook enforces this.
- **Integration owner:** a single `integration` session (or you) owns `main`, applies contract changes,
  runs the end-to-end `scorito build-entry` smoke after each wave, and produces the dated entry snapshot.
- **Adversarial review:** a `quant-reviewer` subagent (fresh context, sees only the diff + the WP spec's
  acceptance criteria) reviews each package PR before merge (research §6 / `/code-review`).

## Late-refresh schedule (odds sharpen at close; lineups land late)

- **T-3h before each deadline:** `scorito refresh` re-pulls de-vigged odds (free tier, a few credits),
  recomputes grids, re-emits the fill-sheet + a diff vs the previous entry.
- **Knockouts only:** optional API-Football lineup/injury pull in the 20–40 min pre-kickoff window.
- Every refresh writes a new hashed snapshot to `docs/runs/` (reproducibility, R-REPRO).
