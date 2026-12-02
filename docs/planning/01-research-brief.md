# Research Brief — wc-scorito-ai (distilled)

> Source: 14-agent research workflow run 2026-06-09 (10 domain researchers → 3 adversarial
> critics → 1 synthesizer). Full transcript archived in the session task output.
> **Confidence labels are explicit. Treat anything not marked LOCKED as overridable.**
> This file is the single reference the implementation/brainstorm agents read first.

---

## 0. TL;DR for implementers

- A **submittable group-stage entry is achievable for ~$0** within the 2-day window. The
  three load-bearing dependencies were re-verified **live on 2026-06-09**: the full 72-match
  draw is in `martj42/international_results` (CC0, no key), `penaltyblog==1.11.0` installs from
  wheels (no compiler), and live WC2026 odds are on The Odds API **free** tier.
- **Architecture = market-anchored expected-points optimizer.** Per match: de-vig live
  1X2 + O/U 2.5 → invert to (λ, μ) → apply a globally-fixed Dixon-Coles ρ → build a score
  grid → `argmax` expected Scorito points. **History-trained model is a fallback only.**
- **The scoring rules are the objective function and are only partially verified.** Make every
  scoring constant a config value with a `source`/`confidence` flag; the EV step must be
  rule-agnostic. **Do not hardcode disputed numbers.**

---

## 1. Scorito WK 2026 scoring rules — LOCKED vs DISPUTED

### LOCKED (primary source: blog.scorito.com, re-verified live 2026-06-09)

- **6 phases**: group stage + 5 knockout rounds (`groepsfase + 5 finalerondes`). Submission is
  phase-by-phase, each with its own deadline.
- **Topscorer position RATIO = 4 : 2 : 1** (defender/keeper : midfielder : attacker per goal).
  Verbatim blog: `verdedigers (64) en middenvelders (32) ... aanvallers (16)`. The *ratio* is
  stable across every source and every edition (EK2024, WK2022).
- **Topscorer points scale up each knockout round**; a final-round goal ≈ 3× a group-stage goal
  (final defender = 192/goal in the blog example).
- **Champion bonus exists** (~250 pts), locked at the opening-match deadline, **cannot be changed**
  mid-tournament. (Medium-high; 250 consistent across sources incl. EK2024, but possibly rescaled.)
- **Group-stage deadline: Thu 11 June 2026, 21:00 CET** (before the opening match).
- Knockout results count **120 minutes incl. extra time; penalty shootouts do NOT count** toward
  the recorded score. (Medium.)

### ✅ VERIFIED 2026-06-09 from the in-app Scorito rules (user-provided screenshots) — R1 RESOLVED

The full objective is now `verified` and lives in [`config/scoring_rules.yaml`](../../config/scoring_rules.yaml).
**All per-round values are LINEAR in the round index r** (GROUP=1, R32=2, R16=3, QF=4, SF=5, FINAL=6):

| Component | Formula | GROUP→FINAL |
|---|---|---|
| Match **exact** | 45·r | 45 / 90 / 135 / 180 / 225 / 270 |
| Match **toto** | 30·r | 30 / 60 / 90 / 120 / 150 / 180 |
| Topscorer/goal **DEF=GK** | 32·r | 32 / 64 / 96 / 128 / 160 / 192 |
| Topscorer/goal **MID** | 16·r | 16 / 32 / 48 / 64 / 80 / 96 |
| Topscorer/goal **ATT** | 8·r | 8 / 16 / 24 / 32 / 40 / 48 |

- **exact:toto = 1.5:1** every round; **topscorer DEF:MID:ATT = 4:2:1** every round.
- **Exact and toto do NOT stack** — score = max(exact, toto, 0). (In-app example: predict 2-1, it ends
  4-2 → only the 30 toto.) **No closeness tier, no goal-difference bonus, no progression ladder.**
- **Topscorer counts: 6 in the group phase (score across that team's 3 group matches), 4 per KO round** (re-picked each round).
- **Group standings: 25 per correct position, max 100/group**, derived automatically from match predictions.
- **Champion bonus: 250** (the "bonusvraag"), locked at the group deadline, unchangeable.
- **Only goals score** for topscorers (no assists/cards); **own goals = 0**; **penalty-shootout goals do NOT count**;
  a penalty in regular/extra time does; KO result is taken **after extra time (120 min)**.
- **Predicted-standings tiebreaker order (verified, exact):** ① H2H points ② H2H goal-diff ③ H2H goals
  ④ re-apply ①–③ among teams still level ⑤ overall goal-diff ⑥ overall goals ⑦ FIFA ranking.
  *(This also settles the WC2026 group tiebreaker question for WP2/WP5 standings — it matches FIFA's H2H-first order.)*
- **Operational edges:** a removed/injured picked topscorer gets **no replacement** that phase (→ favor
  low-withdrawal-risk picks; group topscorers lock for all 3 matches at the 11 June deadline);
  **pool-rank ties go to the earliest-registered entrant → register the account early.**
- **Deadline confirmed: group phase Thu 11 June 2026, 21:00 CEST.**

**Implication:** R1 drops from *critical* to *resolved*. The rule-agnostic config + provisional-gate
design is retained (good hygiene + per-round KO values), now populated with `verified` values, so the
optimizer runs in `--strict-rules` mode. The point budget per group entry (informs where EV lives):
72×45 = **3 240** max match pts ≫ 12×100 = **1 200** standings ≫ topscorers (6 picks, high variance)
≫ **250** champion. → getting **totos right across 72 matches dominates**; exact-score upside and
standings are second-order; champion is small but a cheap differentiator.

---

## 2. FIFA World Cup 2026 format — LOCKED (Wikipedia, high confidence)

- **48 teams, 12 groups of 4, 72 group matches, 104 total matches.** Tournament **11 June – 19 July 2026**.
- Qualification: **top 2 of each group (24) + 8 best third-placed teams → Round of 32** → R16 → QF → SF
  → Final + 3rd-place playoff.
- **Host nations pre-allocated and play at home (NON-neutral):** Mexico (Group A), Canada (Group B),
  United States (Group D). All other group matches are neutral. *(martj42 `neutral` flags already encode
  this — verified.)*
- **Medium-confidence (needs FIFA Regulations PDF, only matters for the tournament sim, NOT the group
  entry):** group tiebreaker order (head-to-head first, then overall, then fair-play, then *FIFA ranking*
  — new for 2026); ranking of the 8 best thirds; Annex C bracket-slotting table (C(12,8)=495 combinations).

---

## 3. Stack validation

### penaltyblog — VALIDATED (use it)

- `penaltyblog==1.11.0` (rel. 2026-06-02), Python 3.10–3.14, **prebuilt wheels incl. macOS arm64** (no
  compiler). `import penaltyblog as pb`.
- `pb.models`: `PoissonGoalsModel`, `BivariatePoissonGoalModel`, `DixonColesGoalModel`,
  `ZeroInflatedPoissonGoalsModel`, `NegativeBinomialGoalModel`, `WeibullCopulaGoalsModel`,
  `BayesianGoalModel`, `HierarchicalBayesianGoalModel`. Plus `goal_expectancy`, `dixon_coles_weights`,
  `FootballProbabilityGrid`.
- Constructor e.g. `DixonColesGoalModel(goals_home, goals_away, teams_home, teams_away, weights=None, neutral_venue=None)`
  — **per-match time-decay weights AND neutral_venue supported at fit time.**
- `predict(home_team, away_team, max_goals=15, normalize=True, neutral_venue=False)` → `FootballProbabilityGrid`
  with `.home_draw_away`, `.home_win/.draw/.away_win`, `.both_teams_to_score`, `.total_goals('over', 2.5)`,
  `.asian_handicap('home', 1.5)`, the score matrix, and fitted params (`get_params()`).
- `pb.ratings`: `Elo` (with home advantage + draw prob), `PiRatingSystem`, `Massey`, `Colley`.
- `pb.scrapers`: `ClubElo`, `FBRef`, `FootballData` (football-data.co.uk odds), `Understat`. **FBRef
  scraper is European-domestic-leagues only — NOT World Cup.** For WC national-team stats use
  `soccerdata` (lists `INT-World Cup`) or `worldfootballR`. Scrapers are third-party-HTML fragile; smoke-test.
- **Ships modules that collapse scope:** `pb.implied` (de-vig), `pb.metrics` (RPS, Brier, Ignorance),
  `pb.betting` (Kelly), `pb.backtest`. penaltyblog's own test found **multiplicative de-vig most accurate**
  (RPS 0.19724); method choice is near-negligible.
- **Verify at integration:** that Bayesian/Stan models actually import in 1.11.0 (readthedocs changelog is
  stale); that scrapers still return data.

### The Odds API — VALIDATED (free tier suffices for group MVP)

- Sport key **`soccer_fifa_world_cup`**. Live WC2026 per-match odds confirmed (Pinnacle, Betfair EU, Sky Bet):
  `h2h` / `h2h_3_way` (1X2), `totals` (O/U 2.5), `spreads`, `btts`, `player_goal_scorer_anytime`.
- **NO correct-score / exact-score market** — scorelines must be modeled from 1X2 + O/U.
- Free Starter = **500 credits/mo**. Live call cost = `markets × regions` (e.g. h2h+totals, 1 region = 2
  credits). **Historical endpoint = 10× cost** → the backtest budget trap; skip for the deadline.
- Paid tiers: $30/20k, $59/100k, $119/5M. Regions: us, us2, uk, eu, au. Pinnacle in EU.
- Compute de-vig yourself (penaltyblog `pb.implied`); don't pay a "no-vig" vendor.

### API-Football — DROP from MVP

- `league=1, season=2026`; endpoints for fixtures/teams/squads/lineups/injuries/topscorers exist.
  Lineups land **20–40 min before kickoff**. Free = 100 req/day; Pro $19/mo = 7,500/day (higher tiers'
  pricing is 403-blocked/conflicting).
- **Not needed for the group entry** — martj42 already has the fixtures+matchups free; squads/positions
  come from Wikipedia. Reconsider only for **live lineups/injuries during knockouts**.

### Historical / training data — VALIDATED

- **`martj42/international_results`** (GitHub raw, CC0, no key, updated through 2026-06-08):
  - `results.csv` cols: `date,home_team,away_team,home_score,away_score,tournament,city,country,neutral`
    (49,445 rows; 1872→2026; **future fixtures have score=`NA` — filter them**; **WC2026 draw present with
    real matchups + correct neutral flags**).
  - `goalscorers.csv` cols: `date,home_team,away_team,team,scorer,minute,own_goal,penalty` (**8 cols, incl.
    `minute` — the brief's 7-col assumption was wrong**).
  - `shootouts.csv`: `date,home_team,away_team,winner,first_shooter`.
  - `former_names.csv`: `current,former,start_date,end_date` (use for rename reconciliation).
  - Naming rule: **team columns use CURRENT names; venue `country` column uses HISTORICAL name.**
- **Elo:** Kaggle `saifalnimri/international-football-elo-ratings` (`date,team,rating,change`; CC0; **ends
  2025-12-13 → must be extended/re-scraped for 2026**; needs a name crosswalk to martj42).
- **Euro backtest:** `openfootball/euro` (CC0, Euro 2020/2024 scores+goalscorers). martj42 already contains
  WC2022 + Euro2020/2024 matches, so a separate set is usually unnecessary.
- Kaggle API key only needed for the Kaggle CLI path; GitHub raw needs none.

### Player squads/positions — Wikipedia (free)

- `2026 FIFA World Cup squads` (Wikipedia): per-player position + club, all 48×26. Final squads confirmed
  **2026-06-02**. Use for the player→position→team crosswalk that the topscorer EV needs.

---

## 4. Methodology — LOCKED principles (primary-sourced)

- **Dixon-Coles (1997)**: independent Poisson + low-score τ correction (reweights 0-0/1-1/1-0/0-1) to fix
  draw underestimation. 2N+2 params (attack/defence per team, home γ, dependence ρ). MLE fit; time-decay
  `φ(t)=exp(-ξt)`, ξ≈0.0015–0.0023/day.
- **Karlis-Ntzoufras (2003) bivariate Poisson**: shared component λ₃ induces score correlation.
- **De-vig**: multiplicative / power / Shin. **Use multiplicative** (empirically ~best, negligible diff).
  Reparametrize as supremacy=λ−μ, total=λ+μ for a well-behaved solve.
- **Identifiability**: 1X2 + O/U 2.5 = **3 constraints** → identifies λ, μ + one shape param **only if ρ is
  fixed**. **Fix ρ globally** (~−0.13 from history); do NOT free ρ per match (under-determined → overfit).
- **Scoring metric = RPS** (Ranked Probability Score), ordinal-appropriate (Constantinou & Fenton 2012).
  Brier/log-loss secondary; accuracy is NOT a headline metric. Add a **reliability/calibration diagram**.
- **Scoreline pick**: the **mode is non-elicitable** (Gneiting/Heinrich) ⇒ the modal scoreline is generally
  NOT the EV-maximizing pick. `argmax` E[points] over the score grid. Empirically: bias to low decisive
  scores (1-0) over inflated (3-0); avoid over-picking draws (~20% base rate).
- **Pool game theory**: Clair & Letscher (2007) — expected-RETURN strategy that **models opponents +
  prize-sharing** beats expected-score even in large pools; Kaplan & Garstka (2001) for expected-score
  brackets. **Common Random Numbers** across candidate entries for low-variance strategy comparison.
  **Parametric bootstrap** of strength params to propagate uncertainty (only coherent for the *trained*
  branch — for the market-anchored core, sample market-implied uncertainty instead).

---

## 5. Pool mechanics — LOCKED

- Scorito is the largest NL pool: **WK2022 ≈ 650k entrants; EK2024 ≈ 1.1M.** Tiered **top-N prizes** (not
  winner-take-all); national `algemeen klassement` + private subleagues (join until kickoff).
- Entry = predict all **72 group scores** + **topscorers** (count disputed) + **1 champion** (locked at
  opening deadline). Knockout topscorer/match picks made **later, per round** → deferring them is a
  structural edge; do not rush them for 11 June.
- Submission is **web/app only — no CSV/bulk import and no public API found.** → emit a human-readable
  fill-sheet now; a Playwright submit-adapter is a later, optional layer.
- **Scorito publishes NO public crowd-pick/ownership data.** Contrarian leverage has no measured input;
  `odds = ownership` is circular. Build any contrarian layer on qualitative crowd signals (field over-picks
  the favorite champion, over-picks draws, over-picks 3-0) and treat results as fragile.

> **Objective nuance to resolve:** user chose "large public pool → P(win)". Research caveat: in a 1M+
> tiered-prize national pool, literal P(finish 1st) is near-hopeless and demands extreme variance;
> **expected prize-EV / expected-rank with mild contrarian leverage** is the sane large-pool target,
> while aggressive contrarianism fits a **small (<50) subleague**. Architecture keeps the objective
> swappable; see [risk register](04-risk-register.md) R-OBJ.

---

## 6. Overnight agent harness / devcontainer — LOCKED facts

- Official path: image `mcr.microsoft.com/devcontainers/base:ubuntu` + feature
  `ghcr.io/anthropics/devcontainer-features/claude-code:1.0`. Reference `.devcontainer/` (devcontainer.json
  - Dockerfile + `init-firewall.sh`) runs Claude as non-root `node` user, which is what makes
  `--dangerously-skip-permissions` (= `--permission-mode bypassPermissions`) usable unattended.
- `init-firewall.sh` = **default-deny egress** (`iptables -P OUTPUT DROP`) + ipset allowlist (npm,
  api.anthropic.com, sentry/statsig, vscode, GitHub IP ranges from api.github.com/meta, DNS, SSH, host
  subnet). **We MUST widen the allowlist** to: `the-odds-api.com`, `api.the-odds-api.com`,
  `raw.githubusercontent.com`, `*.wikipedia.org`, `openrouter.ai`, `v3.football.api-sports.io`,
  `fbref.com`, `pypi.org`/`files.pythonhosted.org`. Requires `--cap-add=NET_ADMIN --cap-add=NET_RAW`.
- **Runaway/cost caps (print mode):** `--max-turns N` (no default!) and `--max-budget-usd X` (hard $ cap).
  `--token-budget` does **NOT** exist (secondhand myth). Backstop with Console workspace spend + rate limits,
  `MAX_THINKING_TOKENS=8000`, prefer Sonnet/Haiku for subagents.
- **Self-closing loop:** give Claude a deterministic check (test suite / backtest gate) and gate the stop
  with a **Stop hook** (blocks turn until check passes; CC overrides after 8 consecutive blocks) and/or a
  `/goal`. Add an **adversarial review subagent** (or `/code-review`) over the diff before "done".
- **Parallelism:** built-in git worktrees (`claude --worktree`, or subagent `isolation: worktree`); give
  each its own DB/port/fixtures; `-p`+`--worktree` worktrees are NOT auto-cleaned.
- **Audit:** JSONL transcripts at `~/.claude/projects/<project>/<session>.jsonl`; tee `--output-format
  stream-json --verbose` to per-task logs; capture final `--output-format json` (has `total_cost_usd`).
- **Agent teams** (`CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1`) cost ~7× — use Sonnet, keep small, clean up.
- **Note:** from **2026-06-15**, `claude -p`/Agent SDK on subscription plans draw a separate monthly Agent
  SDK credit — confirm headroom or use an API key + Console spend limit for all-night runs.

---

## 7. What the critics flagged (carry into the risk register)

- **R1 (critical):** every absolute scoring constant is unverified against a primary source → rule-agnostic
  config + refuse-to-run gate.
- **R2 (high):** market-anchor vs train-to-beat-market were proposed as if complementary; they compete.
  → market is the single source of truth; trained model is fallback only; no edge claim required.
- **R3 (high):** wrong objective (E[points] vs P(win)) for the actual pool → confirm pool type; swappable objective.
- **R4 (med):** independent-match assumption mis-states variance for P(finish top-N) → strength-draw MC + CRN if/when built.
- **R5 (med):** de-vig method tuning is complexity-without-value → multiplicative, stop.
- **R6 (med):** backtest can validate per-match RPS (decent N) but NOT pool-rank (1 tournament = 1 sample) → don't overclaim.
- **R7 (med):** identifiability — fix ρ globally, don't free per match.
- **R8 (med):** topscorer position-mapping errors flip EV (DEF goal ≤4× ATT) → authoritative positions + manual spot-check.
