# wc-scorito-ai

A market-anchored expected-points optimizer for the **Scorito WK 2026** football pool (FIFA World Cup 2026).
Bookmaker odds are turned into per-match score distributions, and the entry is chosen to maximise expected
Scorito points under the verified scoring rules in [`config/scoring_rules.yaml`](config/scoring_rules.yaml).
The edge is the decision layer (EV under the actual rules, joint with the implied group table), not a better
goals model than the market.

**Status:** finished. It was used live for the 2026 pool: group stage plus R16, QF and SF knockout builds
(snapshots in [`docs/runs/`](docs/runs/)). See the [retrospective](docs/RETROSPECTIVE.md).

## Quick start (offline demo)

No API keys, no network. Uses a synthetic fixture with fictional teams ([`examples/demo/`](examples/demo/)).

```bash
uv sync
uv run python scripts/demo.py
```

Excerpt of the real output:

```text
SYNTHETIC DEMO: fictional teams, invented odds, no network, no API keys

Group A scoreline picks (expected-points optimal, coupled to the implied table)
Match               P(1/X/2) de-vigged    lambda/mu    Pick       EP  Next best
Team A v Team B     0.53/0.26/0.21        1.71/1.00    1-0      17.2  2-1 (17.2), 2-0 (17.2)
Team C v Team D     0.36/0.30/0.34        1.30/1.24    1-0      12.2  2-1 (12.1), 2-0 (11.9)
...
Topscorer picks (position multiplier is in the points per goal)
Player              Pos   E[goals]      EP
Alpha Defender      DEF       0.56    18.1
Alpha Midfielder    MID       0.81    12.9
Alpha Forward       ATT       1.50    12.0
...
Expected points: matches 89.9 + standings 39.8 + topscorers 79.3 = 209.0
```

## How it works

1. **De-vig** 1X2 and over/under 2.5 odds (multiplicative, [ADR-0004](docs/planning/adr/ADR-0004-multiplicative-devig.md)).
2. **Invert** to per-match goal expectancies (lambda, mu) at a fixed global Dixon-Coles rho
   ([ADR-0008](docs/planning/adr/ADR-0008-fixed-global-rho.md)); a history-fitted model is only a fallback.
3. **Dixon-Coles score grid** per match.
4. **Pick scorelines** by true expected Scorito points over the whole grid (not the modal score), optimised
   jointly with the group table the picks imply, since standings points are derived from them.
5. **Topscorers** from de-vigged anytime-scorer odds, weighted by the position multiplier in the rules (a
   defender's goal is worth more than a striker's), with an expected-goals floor.
6. **Champion** from de-vigged outright odds.
7. Optionally, a **contrarian joint optimizer** simulates the whole tournament and optimises a different
   objective (`expected_rank`, `p_win`) against a modelled field, for an additional entry with a different objective
   ([ADR-0012](docs/planning/adr/ADR-0012-global-joint-simulation-optimizer.md)).

| Package | Responsibility |
|---|---|
| `scorito_contracts` | Shared types, errors, settings, scoring rules loader |
| `scorito_data` | The only network/cache layer: odds, historical results, squads |
| `scorito_match_model` | De-vig, lambda/mu inversion, Dixon-Coles grid, history fallback |
| `scorito_scorelines` | EV-optimal group scorelines coupled to the implied table |
| `scorito_topscorers` | Position-weighted topscorer expected points |
| `scorito_tournament` | Monte-Carlo tournament simulation, champion pick |
| `scorito_strategy` | Entry assembly, objectives, fill-sheet and sanity panel |
| `scorito_jointopt` | Joint simulation optimizer (contrarian engine) |
| `scorito_backtest` | Walk-forward backtest, RPS/Brier metrics, rule scoring, gate |
| `scorito_orchestration` | Pipeline, `scorito` CLI, reproducibility snapshots |

Packages live in `packages/<name>/src/scorito_<name>/`. Modeling and decision packages are offline and
deterministic.

## Running it for real

```bash
cp .env.example .env    # then fill in the keys below
uv run scorito build-entry --phase GROUP --strict-rules
```

Keys (see [`.env.example`](.env.example)):

- `ODDS_API_KEY`: [The Odds API](https://the-odds-api.com), the project used a paid 20K-credit/month tier.
- `LLM_API_KEY`: [OpenRouter](https://openrouter.ai), cheap models for the player-name crosswalk.

CLI commands (`uv run scorito <command> --help` for flags):

| Command | Purpose |
|---|---|
| `build-entry` | Build an entry; `--phase GROUP` or `R32/R16/QF/SF/FINAL`; `--objective {ev_points,expected_rank,p_win}` |
| `refresh` | Late refresh: re-pull odds and rebuild (same flags) |
| `backtest` | Calibration backtest on past tournaments (`--gate`, `--datasets WC2022 EURO2024`) |
| `reproduce` | Verify a saved snapshot from a run directory or `entry.json` |

Notes:

- The odds cache is write-once: a cached snapshot is replayed with zero credits. Odds credits are
  budget-guarded (`ODDS_API_CREDIT_BUDGET`).
- Each build writes a fill-sheet, sanity panel and hashed snapshot to `docs/runs/`. The committed snapshots
  omit the odds-derived `grids.json` (gitignored), so they show the picks but cannot be regenerated without
  your own odds pull.
- Entries are submitted by hand from the fill-sheet; there is no Scorito integration
  ([ADR-0002](docs/planning/adr/ADR-0002-manual-submission-adapter.md)).
- Set-piece metrics are bring-your-own: see `scripts/fetch_setpiece_metrics.py` and
  [`DATA_SOURCES.md`](DATA_SOURCES.md).

## Results

From the [retrospective](docs/RETROSPECTIVE.md), group stage, run `20260609T155029Z` (the submitted group-stage entry). Actual points are recomputed from public
results, not Scorito's official totals:

- Scorelines: actual 1500 vs expected 1424.4
- Standings: actual 925 vs expected 720.8 (37/48 positions correct vs 28.8 expected)
- Topscorers: actual 112 vs expected 209.7
- Champion: ESP picked, Spain won the final (250 points vs 38.7 expected)
- Final standing: top 7.1% of 1,162,015 entries (approximate rank 82,000)

Saved knockout entries, actual vs expected total: R16 588 vs 573.3, QF 760 vs 436.0, SF 0 vs 243.4. No R32
or Final entry was saved, so those rounds are not scored.

The retrospective also covers the other saved runs, calibration by predicted-EV quartile, and what was and
was not resolvable from the data. Regenerate with `scripts/retrospective.py --martj42-dir <dir>` (public CC0
results from [martj42/international_results](https://github.com/martj42/international_results)).

## Development

```bash
uv run pytest -m "not slow"   # about 7 minutes
uv run pytest                 # full suite, about 10 minutes
uv run ruff check .
```

CI ([`.github/workflows/test.yml`](.github/workflows/test.yml)) runs `ruff check`, the non-slow tests and
`scripts/demo.py` on every push and pull request. Conventions and non-negotiables are in
[`AGENTS.md`](AGENTS.md); design decisions are in [`docs/planning/adr/`](docs/planning/adr/).

## How it was built

The project was planned in [`docs/planning/`](docs/planning/) (decision log, research brief, data
contracts, dependency graph, risk register, work packages) and then largely implemented by AI coding agents
working in a sandboxed devcontainer with a default-deny firewall and a ruff + pytest gate per iteration
([`docs/planning/08-devcontainer-and-harness.md`](docs/planning/08-devcontainer-and-harness.md),
[ADR-0010](docs/planning/adr/ADR-0010-overnight-autonomy-sandbox.md)).

## Data and licensing

Sources and their licenses are listed in [`DATA_SOURCES.md`](DATA_SOURCES.md).
`data/static/players.csv` is derived from Wikipedia squad lists (CC BY-SA 4.0). Code is MIT, see
[`LICENSE`](LICENSE). This project is not affiliated with Scorito or FIFA.
