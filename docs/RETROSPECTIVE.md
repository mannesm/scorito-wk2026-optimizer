# Retrospective

Expected vs actual points for the saved group-stage and knockout runs, and for the group-stage champion picks. Reproduce with:

```bash
uv run python scripts/retrospective.py --martj42-dir <dir-with-results.csv-goalscorers.csv-shootouts.csv>
```

The three CSVs come from the public CC0 dataset <https://github.com/martj42/international_results> (not committed here). `--cache <path-to>/data/cache` instead reads the local group-stage cache and prints identical group-stage tables, but cannot score knockouts or the champion.

The tables under "Inputs" through the champion section are the script output, verbatim (regenerate; do not edit by hand). The surrounding prose is hand-written from those tables.

## The main entry

- Optimizer: market-anchored expected-points maximisation under `config/scoring_rules.yaml`.
- Run `20260609T155029Z` is the group-stage entry the owner submitted (confirmed by the owner). This retrospective covers the main entry only.
- Actual points are recomputed here from public match results under `config/scoring_rules.yaml`; they are not Scorito's official totals.
- Knockout runs saved: R16 (1), QF (2, identical picks and EV), SF (1). No R32 or Final entry was saved, so those two rounds are not scored.
- Actual results come from the public martj42 `results.csv`, `goalscorers.csv` and `shootouts.csv`, covering the whole tournament. Scores include extra time and exclude shootouts, matching `ko_score_basis: after_extra_time`. The champion is the winner of the final, decided from its score (a level score would use `shootouts.csv`).
- Scoring uses the repo's own `scorito_backtest.rule_scoring` (scorelines, standings, topscorers, champion). Only glue added: matching fixtures and goalscorers to the entry. Knockout picks are matched to actual matches by team pair (orientation-safe) and every pick must match exactly one match. Topscorers count goals in that round's matches only, scored at the round's per-goal value. Own goals score 0, in-play penalties count, shootout goals are not in the data.

## Inputs

- Group matches matched to actual results: 72/72
- Goal rows reconcile with final score in 72/72 matches; own goals in data: 12 (scored 0); penalty goals: 8 (scored)
- Actual goals/match: 2.99

## Group-stage runs (actual vs expected, champion excluded)

| run | objective | scorelines act/exp | standings act/exp | topscorers act/exp | total act | total exp |
|---|---|---|---|---|---|---|
| 20260609T023608Z | expected_rank | 1500 / 1423.9 | 900 / n/a | 16 / 17.3 | 2416 | n/a (no standings EV saved) |
| 20260609T025934Z | expected_rank | 1500 / 1424.4 | 925 / n/a | 16 / 17.3 | 2441 | n/a (no standings EV saved) |
| 20260609T030521Z | expected_rank | 1500 / 1424.4 | 925 / n/a | 32 / 262.6 | 2457 | n/a (no standings EV saved) |
| 20260609T031855Z | expected_rank | 1500 / 1424.4 | 925 / n/a | 80 / 207.8 | 2505 | n/a (no standings EV saved) |
| 20260609T031949Z | expected_rank | 1500 / 1424.4 | 925 / n/a | 80 / 207.8 | 2505 | n/a (no standings EV saved) |
| 20260609T032103Z | expected_rank | 1500 / 1424.4 | 925 / 720.8 | 80 / 207.8 | 2505 | 2353.0 |
| 20260609T032443Z | expected_rank | 1500 / 1424.4 | 925 / 720.8 | 80 / 207.8 | 2505 | 2353.0 |
| 20260609T032502Z | expected_rank | 1500 / 1424.4 | 925 / 720.8 | 80 / 207.8 | 2505 | 2353.0 |
| 20260609T134030Z | ev_points | 1500 / 1424.4 | 925 / 720.8 | 80 / 207.8 | 2505 | 2353.0 |
| 20260609T155029Z | ev_points | 1500 / 1424.4 | 925 / 720.8 | 112 / 209.7 | 2537 | 2354.9 |

Runs with identical scoreline AND topscorer picks:
- 20260609T023608Z
- 20260609T025934Z
- 20260609T030521Z
- 20260609T031855Z, 20260609T031949Z, 20260609T032103Z, 20260609T032443Z, 20260609T032502Z, 20260609T134030Z
- 20260609T155029Z

## Detail: 20260609T155029Z (submitted group-stage entry)

- Scoreline hits: exact 8, toto-only 38, miss 26 (of 72)
- Actual per-match mean 20.83 (SD 16.42, SE 1.94) vs expected per-match mean 19.78
- Scorelines: actual 1500 vs expected 1424.4 (+75.6; +0.54 empirical SE)
- Standings: actual 925 vs expected 720.8; positions correct 37/48 vs expected 28.8/48

Binned by predicted match EV (quartiles of 18 matches):

| bin | mean predicted EV | mean actual pts | exact | toto-only | miss |
|---|---|---|---|---|---|
| Q1 | 14.45 | 13.33 | 2 | 5 | 11 |
| Q2 | 17.84 | 20.00 | 2 | 9 | 7 |
| Q3 | 21.08 | 25.83 | 1 | 14 | 3 |
| Q4 | 25.77 | 24.17 | 3 | 10 | 5 |

Topscorer picks (actual goals vs expected goals, GROUP phase):

| player | pos | team | exp goals | act goals | exp pts | act pts |
|---|---|---|---|---|---|---|
| Kai Havertz | MID | GER | 2.97 | 2 | 47.6 | 32 |
| Florian Wirtz | MID | GER | 2.54 | 0 | 40.7 | 0 |
| Jamal Musiala | MID | GER | 2.32 | 1 | 37.2 | 16 |
| Erling Haaland | ATT | NOR | 3.71 | 4 | 29.7 | 32 |
| Marcel Sabitzer | MID | AUT | 1.73 | 1 | 27.7 | 16 |
| Mikel Oyarzabal | ATT | ESP | 3.36 | 2 | 26.9 | 16 |

Topscorer goals: actual 10 vs expected 16.64

Standings by group (positions correct of 4):

| group | correct |
|---|---|
| A | 1 (MEX KOR CZE ZAF pred vs MEX ZAF KOR CZE actual) |
| B | 4 (CHE CAN BIH QAT pred vs CHE CAN BIH QAT actual) |
| C | 4 (BRA MAR SCO HTI pred vs BRA MAR SCO HTI actual) |
| D | 2 (USA TUR PRY AUS pred vs USA AUS PRY TUR actual) |
| E | 2 (GER ECU CIV CUW pred vs GER CIV ECU CUW actual) |
| F | 4 (NLD JPN SWE TUN pred vs NLD JPN SWE TUN actual) |
| G | 4 (BEL EGY IRN NZL pred vs BEL EGY IRN NZL actual) |
| H | 2 (ESP URY CPV SAU pred vs ESP CPV URY SAU actual) |
| I | 4 (FRA NOR SEN IRQ pred vs FRA NOR SEN IRQ actual) |
| J | 4 (ARG AUT DZA JOR pred vs ARG AUT DZA JOR actual) |
| K | 2 (PRT COL COD UZB pred vs COL PRT COD UZB actual) |
| L | 4 (ENG HRV GHA PAN pred vs ENG HRV GHA PAN actual) |

## Knockout runs (actual vs expected)

Inputs:

- R16 20260704T092821Z: 8/8 picks matched to actual matches (2026-07-04 to 2026-07-07); goal rows equal final score in 8/8 matches; own goals 0 (scored 0), penalty goals 4 (scored)
- QF 20260709T091853Z: 4/4 picks matched to actual matches (2026-07-09 to 2026-07-11); goal rows equal final score in 4/4 matches; own goals 0 (scored 0), penalty goals 0 (scored)
- QF 20260709T093620Z: 4/4 picks matched to actual matches (2026-07-09 to 2026-07-11); goal rows equal final score in 4/4 matches; own goals 0 (scored 0), penalty goals 0 (scored)
- SF 20260714T150339Z: 2/2 picks matched to actual matches (2026-07-14 to 2026-07-15); goal rows equal final score in 2/2 matches; own goals 0 (scored 0), penalty goals 1 (scored)

| round | run | objective | exact / toto-only / miss | scorelines act/exp | topscorers act/exp | total act | total exp |
|---|---|---|---|---|---|---|---|
| R16 | 20260704T092821Z | ev_points | 0 / 6 / 2 | 540 / 492.1 | 48 / 81.2 | 588 | 573.3 |
| QF | 20260709T091853Z | ev_points | 2 / 2 / 0 | 600 / 349.0 | 160 / 87.0 | 760 | 436.0 |
| QF | 20260709T093620Z | ev_points | 2 / 2 / 0 | 600 / 349.0 | 160 / 87.0 | 760 | 436.0 |
| SF | 20260714T150339Z | ev_points | 0 / 0 / 2 | 0 / 156.9 | 0 / 86.6 | 0 | 243.4 |

Scorelines by match (pick vs actual 120-minute score; points per the round's table):

| round | run | match | pick | actual | pts | exp pts |
|---|---|---|---|---|---|---|
| R16 | 20260704T092821Z | CAN-MAR | 0-1 | 0-3 | 90 | 63.1 |
| R16 | 20260704T092821Z | PRY-FRA | 0-2 | 0-1 | 90 | 86.9 |
| R16 | 20260704T092821Z | BRA-NOR | 2-1 | 1-2 | 0 | 60.7 |
| R16 | 20260704T092821Z | MEX-ENG | 0-1 | 2-3 | 90 | 48.0 |
| R16 | 20260704T092821Z | PRT-ESP | 1-2 | 0-1 | 90 | 58.2 |
| R16 | 20260704T092821Z | USA-BEL | 1-2 | 1-4 | 90 | 44.9 |
| R16 | 20260704T092821Z | ARG-EGY | 1-0 | 3-2 | 90 | 78.8 |
| R16 | 20260704T092821Z | CHE-COL | 0-1 | 0-0 | 0 | 51.4 |
| QF | 20260709T091853Z | FRA-MAR | 1-0 | 2-0 | 120 | 92.8 |
| QF | 20260709T091853Z | ESP-BEL | 2-1 | 2-1 | 180 | 88.8 |
| QF | 20260709T091853Z | NOR-ENG | 1-2 | 1-2 | 180 | 79.7 |
| QF | 20260709T091853Z | ARG-CHE | 1-0 | 3-1 | 120 | 87.6 |
| QF | 20260709T093620Z | FRA-MAR | 1-0 | 2-0 | 120 | 92.8 |
| QF | 20260709T093620Z | ESP-BEL | 2-1 | 2-1 | 180 | 88.8 |
| QF | 20260709T093620Z | NOR-ENG | 1-2 | 1-2 | 180 | 79.7 |
| QF | 20260709T093620Z | ARG-CHE | 1-0 | 3-1 | 120 | 87.6 |
| SF | 20260714T150339Z | FRA-ESP | 2-1 | 0-2 | 0 | 81.7 |
| SF | 20260714T150339Z | ENG-ARG | 1-0 | 1-2 | 0 | 75.2 |

Topscorer picks (goals in that round only):

| round | run | player | pos | team | exp goals | act goals | exp pts | act pts |
|---|---|---|---|---|---|---|---|---|
| R16 | 20260704T092821Z | Kylian Mbappé | ATT | FRA | 0.95 | 1 | 22.8 | 24 |
| R16 | 20260704T092821Z | Ismael Saibari | MID | MAR | 0.42 | 0 | 20.4 | 0 |
| R16 | 20260704T092821Z | Rayan Cherki | MID | FRA | 0.41 | 0 | 19.7 | 0 |
| R16 | 20260704T092821Z | Lionel Messi | ATT | ARG | 0.76 | 1 | 18.4 | 24 |
| QF | 20260709T091853Z | Kylian Mbappé | ATT | FRA | 0.72 | 1 | 23.2 | 32 |
| QF | 20260709T091853Z | Harry Kane | ATT | ENG | 0.68 | 0 | 21.6 | 0 |
| QF | 20260709T091853Z | Lionel Messi | ATT | ARG | 0.67 | 0 | 21.4 | 0 |
| QF | 20260709T091853Z | Jude Bellingham | MID | ENG | 0.32 | 2 | 20.8 | 128 |
| QF | 20260709T093620Z | Kylian Mbappé | ATT | FRA | 0.72 | 1 | 23.2 | 32 |
| QF | 20260709T093620Z | Harry Kane | ATT | ENG | 0.68 | 0 | 21.6 | 0 |
| QF | 20260709T093620Z | Lionel Messi | ATT | ARG | 0.67 | 0 | 21.4 | 0 |
| QF | 20260709T093620Z | Jude Bellingham | MID | ENG | 0.32 | 2 | 20.8 | 128 |
| SF | 20260714T150339Z | Kylian Mbappé | ATT | FRA | 0.62 | 0 | 24.7 | 0 |
| SF | 20260714T150339Z | Jude Bellingham | MID | ENG | 0.28 | 0 | 22.4 | 0 |
| SF | 20260714T150339Z | Lionel Messi | ATT | ARG | 0.50 | 0 | 19.8 | 0 |
| SF | 20260714T150339Z | Harry Kane | ATT | ENG | 0.49 | 0 | 19.7 | 0 |

## Champion

- Final: Spain 1-0 Argentina on 2026-07-19, winner Spain (by score)
- Bonus for a correct pick: 250

| run | champion pick | expected pts | actual pts |
|---|---|---|---|
| 20260609T023608Z | ESP | 65.0 | 250 |
| 20260609T025934Z | ESP | 32.8 | 250 |
| 20260609T030521Z | ESP | 31.1 | 250 |
| 20260609T031855Z | ESP | 32.8 | 250 |
| 20260609T031949Z | BRA | 30.0 | 0 |
| 20260609T032103Z | ESP | 32.8 | 250 |
| 20260609T032443Z | ESP | 32.2 | 250 |
| 20260609T032502Z | ESP | 32.2 | 250 |
| 20260609T134030Z | ESP | 38.7 | 250 |
| 20260609T155029Z | ESP | 38.7 | 250 |

## What worked / what didn't

**Worked** (single tournament, 72 matches; treat as one sample, not validation)

- Scorelines: actual 1500 vs expected 1424.4 (+75.6), about +0.5 empirical standard errors, so consistent with the model's expectation. Per-match mean 20.83 vs 19.78 expected.
- Standings: 925 actual vs 720.8 expected; 37/48 positions correct vs 28.8 expected. Seven groups were predicted exactly. This is a single draw of 12 correlated groups, so the margin over expectation is not evidence of a better-than-modelled standings estimate.

**Did not work**

- Topscorers: 112 actual vs 209.7 expected; goals 10 vs 16.64 expected for the six picks. Wirtz scored 0 goals. Three of six picks were from one team (Germany), so the shortfall is correlated, not six independent misses. Over-estimating E[goals] by about 40% on 6 picks is a small sample.
- Exact scores: 8 of 72 (11%) exact; most points came from correct results (38 toto-only).

**Knockout rounds and champion** (4 saved knockout runs, 14 matches; again a very small sample)

- R16: scorelines 540 actual vs 492.1 expected, topscorers 48 vs 81.2, total 588 vs 573.3. No exact scores; six matches had the right result, two missed.
- QF (both runs scored the same): scorelines 600 vs 349.0 (two exact, two toto-only), topscorers 160 vs 87.0, total 760 vs 436.0. Jude Bellingham's two goals alone were worth 128 at the QF midfielder rate against 20.8 expected for that pick.
- SF: 0 actual vs 243.4 expected. Both scoreline picks missed the result and none of the four topscorer picks scored in the semi-finals.
- Champion: the final was Spain 1-0 Argentina, so the ESP pick earned the 250 bonus (expected 38.7 for the main run). Nine of the ten saved group-stage runs picked ESP; `20260609T031949Z` picked BRA and earned 0.
- R32 and Final: no entry was saved, so those rounds are not scored.

**Limits of the data and method**

- The knockout match ids are hashes; picks were matched to actual matches through the team pairs in each run's `fill_sheet.txt`, which the script checks against `entry.json` (ids and scores).
- Match-outcome probabilities are not stored in `entry.json` (only expected points and top alternatives), so predicted P(exact) vs hit rate cannot be binned; the quartile table above compares predicted EV to actual points only (18 matches per bin; noisy).
- Group-table tiebreaks use the repo's order with the final iso3 fallback; the FIFA-ranking tiebreak input was not supplied, so a group decided on that criterion could differ.

## Pool result

<!-- OWNER: final pool rank, pool size, total points -->
- Final standing: about rank 82,000 of 1,162,015 in Scorito's overall ranking (approximate), i.e. top 7.1% (ahead of 92.9% of entries).
<!-- /OWNER -->
