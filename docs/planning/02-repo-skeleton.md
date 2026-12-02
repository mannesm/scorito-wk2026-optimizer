# Repo Skeleton — wc-scorito-ai

> Status: **PROVISIONAL** (structure LOCKED enough for parallel work; module internals open).
> Conventions: `uv` + Python 3.13, `packages/<name>/`
> monorepo, `pydantic-settings`, `httpx` OpenRouter client, `structlog`, `pytest`.
> See [ADR-0001](adr/ADR-0001-monorepo-uv-layout.md).

## Refinement of the proposed 6-package decomposition

The original brief proposed 6 packages. Research forces three changes (see
[01-research-brief](01-research-brief.md)):

1. **Split out a `contracts` foundation (WP0)** — Pydantic models + the rule-agnostic
   `scoring_rules.yaml` loader + the team/player **crosswalks**. This is the shared upstream
   blocker; everything imports it. Must exist before any package compiles.
2. **Split out a `data` ingest package (WP1)** — the original plan scattered API/CSV pulls across
   modeling packages. Centralising idempotent cached pulls (parquet) behind typed loaders means the
   modeling packages depend on *contracts*, not on live network — they become independently testable
   with fixtures.
3. **Merge original #1 (historical model) + #2 (market calibration) into one `match_model`
   package (WP2)** with an explicit **primary = market / fallback = history** policy. Research showed
   they produce the *same* artifact (a per-match score grid) and proposed-as-complementary was a
   contradiction. One package, one `MatchProbabilityProvider` interface, two backends.
4. **Promote the validation harness to a first-class package (`backtest`, WP7)** — it is the
   correctness anchor and the gate the overnight loop checks itself against.

Net: **8 work packages + 1 orchestration package.** Layered MVP→upside so 1/5/6/7 never block the
deadline (see [03-dependency-graph](03-dependency-graph.md)).

## Tree

```
wc-scorito-ai/
├── pyproject.toml                # uv workspace root; ruff, pytest, pyright config
├── uv.lock
├── .python-version               # 3.13 (penaltyblog wheel range 3.10–3.14)
├── .env.example                  # documents every env var; real .env is gitignored
├── .gitignore                    # .env, .claude/worktrees/, data/cache/, *.parquet
├── .worktreeinclude              # copies .env into agent worktrees
├── README.md
├── CLAUDE.md                     # <200 lines: conventions, how to run, the loop, guardrails
│
├── .devcontainer/                # WP8 — sandbox for the overnight loop
│   ├── devcontainer.json
│   ├── Dockerfile
│   └── init-firewall.sh          # default-deny egress + WIDENED data-domain allowlist
│
├── .claude/                      # WP8 — agent harness (committed, repo-scoped)
│   ├── skills/
│   │   ├── penaltyblog/SKILL.md  # dropped in so agents have the API in context
│   │   └── ship-entry/SKILL.md   # the plan→implement→test→review→commit loop
│   ├── agents/                   # custom subagents (e.g. quant-reviewer, silent-failure-hunter)
│   ├── settings.json             # hooks (Stop gate = backtest; PreToolUse test-output filter)
│   └── goals/                    # /goal definitions the evaluator re-checks
│
├── config/
│   ├── scoring_rules.yaml        # ⭐ the objective function as data (see contracts WP0)
│   ├── tournament_2026.yaml      # groups, hosts (non-neutral), bracket, deadlines
│   └── models.yaml               # OpenRouter profiles CHEAP/AGENTIC/REASONING (DeepSeek/Qwen)
│
├── data/
│   ├── static/                   # ⭐ committed crosswalks (WP0): team_crosswalk.csv,
│   │   │                         #   player_crosswalk.csv, positions.csv
│   └── cache/                    # gitignored raw API/CSV snapshots → parquet (WP1)
│
├── packages/
│   ├── contracts/                # WP0 — shared types, NO heavy deps
│   │   └── src/scorito_contracts/
│   │       ├── __init__.py       # public API via __all__
│   │       ├── settings.py       # pydantic-settings BaseSettings + @lru_cache get_settings()
│   │       ├── scoring.py        # ScoringRules model + loader + provisional-gate
│   │       ├── schemas.py        # Match, FixtureDraw, ScoreGrid, Player, Entry, ... (Pydantic)
│   │       ├── crosswalk.py      # team/player name resolution loaders
│   │       ├── enums.py          # Position, Phase, Region, MarketKey, Confidence
│   │       └── errors.py         # exception hierarchy
│   │
│   ├── data/                     # WP1 — ingest + cache + typed loaders
│   │   └── src/scorito_data/
│   │       ├── interface.py      # DataSource Protocol
│   │       ├── martj42.py  odds.py  squads.py  elo.py
│   │       ├── cache.py          # idempotent parquet cache (hash+timestamp keys)
│   │       ├── llm.py            # OpenRouter httpx client (player crosswalk helper)
│   │       └── service.py        # DataBundle assembler → contracts objects
│   │
│   ├── match_model/              # WP2 — per-match score grid (market primary, history fallback)
│   │   └── src/scorito_match_model/
│   │       ├── interface.py      # MatchProbabilityProvider Protocol -> ScoreGrid
│   │       ├── devig.py          # multiplicative de-vig (wraps pb.implied)
│   │       ├── invert.py         # de-vigged 1X2+O/U -> (λ, μ); fixed ρ; score grid
│   │       ├── history.py        # penaltyblog DixonColesGoalModel fallback (neutral-venue, decay)
│   │       ├── standings.py      # group-table probabilities from match grids
│   │       └── service.py
│   │
│   ├── scorelines/               # WP3 — EV-optimal 72 scoreline picks (rule-agnostic argmax)
│   ├── topscorers/               # WP4 — EV-optimal topscorer slate (xG×multiplier)
│   ├── tournament/               # WP5 — Monte Carlo bracket sim (best-thirds, CRN, uncertainty)
│   ├── strategy/                 # WP6 — objective selection, field/contrarian, Entry + fill-sheet
│   ├── backtest/                 # WP7 — RPS/reliability, point-in-time walk-forward, rule scoring
│   └── orchestration/            # WP8 — CLI entrypoint: build-entry, refresh, the overnight runner
│       └── src/scorito_orchestration/
│           ├── pipeline.py       # MVP path: ingest→match_model→scorelines+topscorers→strategy
│           ├── cli.py            # `scorito build-entry`, `scorito refresh`, `scorito backtest`
│           └── reproduce.py      # hash+timestamp the final entry + predicted probs (audit)
│
├── tests/                        # mirrors packages/*; fixtures = recorded API/CSV snapshots
│   ├── fixtures/
│   └── unit/  integration/
│
└── docs/
    ├── planning/                 # this set of artifacts
    └── runs/                     # overnight loop logs + dated entry snapshots (audit trail)
```

## Rationale (short)

- **`contracts` has no heavy deps** (no penaltyblog/pandas) so every package and every test imports it
  cheaply; it is the only hard cross-package dependency.
- **`config/scoring_rules.yaml` as data, not code** is the central response to the #1 risk: the optimizer
  reads the objective; flipping a value from `provisional` to `verified` re-runs everything with no code
  change. See [ADR-0005](adr/ADR-0005-rule-agnostic-objective.md).
- **`data` isolates the network** so the deadline-critical modeling/decision packages are deterministic
  and testable offline against recorded fixtures (idempotent cached pulls). See
  [ADR-0006](adr/ADR-0006-idempotent-cached-ingest.md).
- **One `match_model` with a `MatchProbabilityProvider` Protocol** lets WP3/WP4/WP5 depend on an
  interface returning a `ScoreGrid`, indifferent to whether it came from market inversion or the history
  model. See [ADR-0003](adr/ADR-0003-market-anchored-primary.md).
- **`orchestration` is thin** — it wires packages and owns the CLI + the reproducibility snapshot; the
  overnight loop drives `scorito build-entry` and gates on `scorito backtest`.
- **`uv` workspace**: each `packages/<name>` is a workspace member with its own `pyproject.toml`; the root
  pins shared dev tooling. Enables `uv run pytest packages/scorelines` per-package in worktrees.

## Naming convention

Python import packages are prefixed `scorito_` (e.g. `scorito_contracts`) to avoid collisions; the
directory under `packages/` is the bare name (`contracts`). One public API per package via `__all__`.
