# Risk & Open-Questions Register — wc-scorito-ai

> Severity = impact × likelihood on **the 11 June group entry** unless noted. Status updated
> 2026-06-09 after the user pasted the verified in-app rules (R1 resolved).

## Risk register

| ID | Risk | Sev | Status | Mitigation / owner |
|---|---|---|---|---|
| **R1** | Wrong scoring constants → wrong objective (was *critical*: every value unverified) | ~~Critical~~ → **Low** | ✅ **Resolved** | User pasted in-app rules → [`config/scoring_rules.yaml`](../../config/scoring_rules.yaml) all `verified`; optimizer runs `--strict-rules`. Residual: re-check if Scorito edits rules pre-tournament. |
| **R2** | Market-anchor vs train-to-beat-market conflated (two competing λ/μ sources) | High | **Designed out** | One `match_model` package: market = primary, history = explicit fallback ([ADR-0003](adr/ADR-0003-market-anchored-primary.md)). No edge claim required. |
| **R-OBJ** | Optimizing the wrong objective for the actual pool | High | ✅ **Resolved 2026-06-09** | Target = **1M+ national pool → `expected_rank`** (expected rank / top-N prize EV with mild leverage), NOT literal P(1st). WP6 default = `expected_rank`; `ev_points` is the MVP backbone; aggressive contrarian only if a small subleague is added. Field model uses qualitative crowd signals (no measured ownership) → treat leverage as fragile. |
| **R3** | Spending the $50 on the wrong things (API-Football, historical-odds backtest) | High | **Designed out** | Drop both from MVP; group entry ships on free tiers. Reserve $50 for knockout upgrades decided after 11 June. See [06-budget](06-budget-spend.md). |
| **R4** | Independent-match assumption mis-states variance for P(finish top-N) (team outcomes are correlated: overperformers win more, advance, and their players score more) | Med | **Designed in** | WP5 draws each team's strength once/sim then simulates all matches + goal attribution jointly; CRN across candidate entries. Low impact for the group MVP (per-match EV is fine for picks). |
| **R5** | De-vig method tuning = complexity without value | Low | **Designed out** | Multiplicative only (penaltyblog's own test ≈ best); no power/Shin knob ([ADR-0004](adr/ADR-0004-multiplicative-devig.md)). |
| **R6** | Over-claiming validation: pool-rank can't be validated on 2–3 tournaments (1 tournament = 1 sample) | Med | **Accepted/guard** | WP7 validates **per-match RPS + score-grid calibration** only; pool-rank results labeled illustrative. |
| **R7** | Identifiability: 1X2 + O/U 2.5 = 3 constraints can't free ρ per match | Med | **Designed out** | Fix ρ globally (~−0.13 from history); solve only (λ,μ) via supremacy/total. |
| **R8** | Topscorer position mis-mapping flips EV (a DEF goal ≈ 4× an ATT goal — verified) | Med→**High** | **Open** | Positions from Wikipedia squads + per-player `position_source` confidence; manual spot-check of the top ~30 candidates; favor confirmed penalty/set-piece takers. Verified-rules make this the **largest remaining modeling risk** for topscorers. Owner: WP1/WP4. |
| **R-DATA** | WC2026 squads/odds not fully populated, or scrapers (Wikipedia/FBref) break silently | Med | **Open — verify at integration** | Smoke-test every loader against live sources on day 1; graceful fallback (odds-ranked attackers if squad positions fail). Idempotent cache so a one-time good pull persists. |
| **R-ODDS-COVERAGE** | Some group matches lack liquid 1X2/O/U near the deadline (weaker nations) | Med | **Open** | History fallback (`match_model` HISTORY source) fills marketless matches; flag low-confidence grids in the sanity panel. |
| **R-TOPSCORER-WITHDRAWAL** | A picked group topscorer is injured/cut after lock → dead pick, **no replacement** (verified rule) | Med | **Designed in** | Pull lineups/injuries as late as possible before the 11 June lock; avoid fitness-doubt players; diversify across teams. |
| **R-REPRO** | Results not auditable after the fact | Low | **Designed in** | `reproduce.py` hashes+timestamps the Entry + all `ScoreGrid`s + the `ScoringRules` digest into `docs/runs/`. |
| **R-AGENT-RUNAWAY** | Overnight loop burns usage or makes unsafe changes | Med | **Designed in** | **Non-root container isolation** (host-safe) + no host secrets mounted + cheap/rotatable keys; `--max-turns` × iteration caps + retry-with-backoff; per-iteration `scripts/gate.sh` (ruff/pytest/backtest); adversarial `quant-reviewer`. Egress firewall available but **OFF by default** (ADR-0010). See [08](08-devcontainer-and-harness.md). |
| **R-AGENT-DIVERGE** | Parallel agents diverge the shared contracts surface | Med | **Designed in** | Interface-first; integration lead owns WP0 + `CONTRACTS_VERSION`; agents file contract-change requests, don't self-edit shared types. See [04](04-dependency-graph.md). |
| **R-SUBSCRIPTION-CREDIT** | From 2026-06-15 `claude -p`/Agent SDK on subscription plans draw a separate monthly credit | Low | **Open** | Confirm headroom before all-night runs, or use an API key + Console workspace spend limit. |
| **R-SUBMIT** | No CSV/API import → manual web/app entry is slow and typo-prone for 72 scores | Low | **Designed in** | Ordered fill-sheet + a checksum/readback in the sanity panel; optional Playwright submit adapter later (submission = "decide later"). |

## Open questions for the user (go/no-go or tuning)

1. **Pool target & objective (R-OBJ):** the big national `algemeen klassement` (1M+) or a specific
   private subleague (size?), and do you want to maximize **expected rank / top-N prize EV** (sane for a
   huge field) or **outright P(1st)** (only rational in a small league)? Default until told: `ev_points`
   for the group entry, with the contrarian layer as post-deadline upside.
2. **Register the Scorito account now** — pool-rank ties break by earliest registration (verified rule),
   and you need the live game to confirm per-round knockout deadlines.
3. **Budget intent:** OK to ship the group entry on **$0** (free tiers) and reserve the $50 for optional
   knockout-phase upgrades? (Recommended.)
4. **Topscorer data depth (R8):** is bookmaker anytime-goalscorer + Wikipedia positions enough, or do you
   want FBref xG depth (adds time)? Default: odds + Wikipedia for the MVP.
5. **Overnight scope cap:** how much token budget for the overnight loop, and may it `git commit` to
   feature branches autonomously (yes, per the "full-auto" choice) — confirm the per-night `--max-budget-usd`.

## Additional risk areas I'm flagging (not in the original brief)

- **Topscorer EV is dominated by the position multiplier, not goal volume** (verified 4:2:1): the optimizer
  will rightly prefer penalty-taking defenders/keepers. **Sanity-guard against degenerate picks** (e.g. a
  backup keeper who never shoots) — require a minimum `E[goals]` floor and a "is actually a scoring threat"
  check, else the multiplier math picks implausible players.
- **Group standings are a coupled, derived score** (25/pos, max 100/group, with the verified H2H-first
  tiebreaker): WP3's scoreline picks must be optimized *jointly* with their implied table, not match-by-match,
  to capture up to 1 200 standings points. This is the subtlest correctness item now that rules are known.
- **Calendar/time-zone correctness:** deadlines are CEST; kickoffs UTC; martj42 dates are date-only.
  An off-by-one here could submit late. Bake TZ-aware datetimes into contracts and assert deadline > now.
- **The host-nation non-neutral flag** must propagate from data → model → sim; a silent default-to-neutral
  understates USA/MEX/CAN. Covered by the `Match.neutral` contract; add a test asserting the 9 host games are non-neutral.
- **Exogenous conditions (weather/heat/altitude/travel/kickoff time):** real effects (heat ↓ goals; Mexico
  City/Guadalajara altitude ↑ goals) but **already priced into the market odds we invert** → modeling them in
  the core is double-counting + an implicit beat-the-market claim. Decision: **not modeled** in the core;
  surfaced only as a qualitative sanity-panel flag for the handful of altitude/extreme-heat venues; allowed in
  the history-fallback path only if a backtest proves it beats the market. See
  [ADR-0011](adr/ADR-0011-exogenous-factors-market-priced.md). (Raised by the user 2026-06-09.)
