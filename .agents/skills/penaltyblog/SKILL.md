---
name: penaltyblog
description: API reference for the penaltyblog library (Dixon-Coles, de-vig, RPS) as used in wc-scorito-ai. Read before touching match_model, backtest, or anything using penaltyblog.
---

# penaltyblog (v1.11.0) — API reference for this project

Install: `uv add penaltyblog==1.11.0` (prebuilt wheels incl. macOS arm64; Python 3.10–3.14; no compiler).
Import: `import penaltyblog as pb`. All facts below verified 2026-06-09 (see docs/planning/01-research-brief.md §3).

## Goal models (`pb.models`)
`PoissonGoalsModel`, `BivariatePoissonGoalModel`, `DixonColesGoalModel`, `ZeroInflatedPoissonGoalsModel`,
`NegativeBinomialGoalModel`, `WeibullCopulaGoalsModel`, `BayesianGoalModel`, `HierarchicalBayesianGoalModel`.
**Use `DixonColesGoalModel` (fast Cython).** Don't use Bayesian/Stan/BivariatePoisson unless a backtest beats it.

```python
model = pb.models.DixonColesGoalModel(goals_home, goals_away, teams_home, teams_away,
                                      weights=None, neutral_venue=None)   # per-match weights + neutral at FIT
model.fit()
grid = model.predict(home_team, away_team, max_goals=15, normalize=True, neutral_venue=False)  # neutral at PREDICT
model.get_params()   # attack/defence per team, home advantage, rho  -> use rho for the global fixed value
```

`weights`: time-decay via `pb.models.dixon_coles_weights(dates, xi=...)` (xi ≈ 0.0015–0.0023/day; tune by backtest).
`neutral_venue=True`: zeroes home advantage (WC games are neutral EXCEPT host MEX/CAN/USA group games).

## FootballProbabilityGrid (what predict() returns)
`.home_draw_away` → [P(home), P(draw), P(away)]; `.home_win/.draw/.away_win`; `.both_teams_to_score`;
`.total_goals('over', 2.5)`; `.asian_handicap('home', 1.5)`; the score-probability matrix; goal expectations.

## De-vig (`pb.implied`) — use MULTIPLICATIVE
penaltyblog's own test found multiplicative most accurate (RPS 0.19724); do NOT add power/Shin tuning (ADR-0004).
Use it to convert decimal odds → de-vigged probabilities for 1X2 + O/U 2.5, then invert to (λ, μ) in WP2.

## Metrics (`pb.metrics`) — for WP7 backtest
RPS (primary, ordinal — Constantinou & Fenton), Brier, Ignorance. Use RPS as the headline metric, NOT accuracy.

## Other modules
`pb.ratings`: `Elo` (home advantage + draw prob), `PiRatingSystem`, `Massey`, `Colley` — Elo derivable here
(no Kaggle needed). `pb.betting`: Kelly. `pb.scrapers`: `FBRef`/`Understat`/`FootballData`/`ClubElo` — **NOTE:
FBRef scraper is European-domestic-leagues ONLY, NOT the World Cup; for WC national-team stats use `soccerdata`.**

## v1.11.0 API corrections (VERIFIED in-repo 2026-06-09 by WP2 — the older snippets above are stale)
- **De-vig:** `pb.implied.calculate_implied(odds, method=pb.implied.ImpliedMethod.MULTIPLICATIVE).probabilities`
  — there is NO `pb.implied.multiplicative`.
- **Predict grid:** the score matrix is `grid.grid`; goal expectations are `grid.home_goal_expectation` /
  `grid.away_goal_expectation` (the `.home_draw_away` / `.total_goals(...)` helpers may also exist — verify).
- **Time decay:** `pb.models.dixon_coles_weights(dates, base_date=...)` takes match dates + a base date
  (NOT a precomputed day-diff array).
- **scipy ≥1.14 read-only-buffer bug:** penaltyblog's Cython loss raises
  `ValueError: buffer source array is read-only` on pandas-backed int arrays. Fix: pass **writable copies**
  to the model — `np.array(goals_home, copy=True)`, etc. (also neutral arrays). WP7/WP5 must do the same.

## Gotchas
- Pin `penaltyblog==1.11.0`; rely on the wheel (not sdist).
- The readthedocs changelog is STALE — trust PyPI/GitHub/docs.pena.lt/y + the in-repo source for signatures.
- Smoke-test scrapers at integration (third-party HTML fragility).
- `get_params()` exposes fitted params — capture them for reproducibility (docs/runs/ snapshots).
