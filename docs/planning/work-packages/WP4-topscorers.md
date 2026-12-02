# WP4 — Topscorers (`scorito_topscorers`)

**Tier:** mvp · **Deadline relevance:** Group-stage topscorer slate is part of the 2026-06-11 21:00 CET submission and is a large, position-weighted share of total points — must ship for the deadline; knockout slates are deferrable per round. · **Depends on:** [WP0 contracts](WP0-contracts.md) (types, `ScoringRules`, crosswalk, `Position`/`Phase`), [WP1 data](WP1-data.md) (`OddsSnapshot` with `player_goal_scorer_anytime`, Wikipedia squads, FBref fallback via `soccerdata`), [WP2 match_model](WP2-match-model.md) (`ScoreGrid` per match for advancement/fixture-count weighting). Consumed by [WP6 strategy](WP6-strategy.md) (assembles `Entry`).

> Conventions: `packages/topscorers/src/scorito_topscorers/` with `__init__/interface/config/service/types/schemas/errors/dependencies`. Pure-decision package — no live network; reads contracts + WP1 loaders. All numeric scoring constants come from [`ScoringRules`](../03-data-contracts.md#2-the-objective-scoringrules-scoringpy), never hardcoded. See [00-decision-log](../00-decision-log.md), [01-research-brief](../01-research-brief.md), [02-repo-skeleton](../02-repo-skeleton.md), [03-data-contracts](../03-data-contracts.md).

---

## 1. Scope — does / does NOT

**Does:**

- Estimate **expected goals per player over a given phase** (`E[goals | phase]`), via two backends with an explicit primary/fallback policy:
  - **PRIMARY (`SCORER_ANYTIME` market):** de-vig bookmaker anytime-goalscorer odds → `P(player scores ≥1 in a match)` → convert to `E[goals/match]` → sum over the player's expected matches in the phase (fixture count × advancement probability).
  - **FALLBACK (club xG proxy):** when market is absent/thin (most players, early), estimate `E[goals/match]` from **club xG/90 + an expected-minutes proxy** pulled from **FBref via `soccerdata`** (Understat/penaltyblog FBRef scraper do **not** cover the WC — see [§4](#4-key-implementation-notes)).
- Multiply `E[goals | phase] × ScoringRules.topscorers[phase].per_goal[player.position]` to get **expected Scorito topscorer points** per player.
- **Rank** candidates by expected points and select the **per-phase count** read from `ScoringRules.topscorers[phase].count` (group count DISPUTED 4 vs 6 — read from config, never assume).
- Surface **THE EDGE**: rank-and-flag under-priced **DEF/GK and MID penalty-takers / set-piece scorers on group-winning favorites**, whose position multiplier (DEF/GK goal worth up to 4× an ATT goal) makes them beat star strikers on an EV basis. Emit a "contrarian value" diagnostic alongside the raw ranking.
- Emit a list of [`TopscorerPick`](../03-data-contracts.md#5-the-entry-schemaspy--the-deliverable) for the requested phase.
- Be **re-runnable per phase** (group, then each knockout round) so knockout slates can be deferred and re-selected when that round's fixtures/odds firm up (structural edge per [01-research-brief §5](../01-research-brief.md)).

**Does NOT:**

- Pull live network data (that is [WP1](#)). It consumes already-loaded typed objects / fixtures.
- Define or verify the scoring numbers (that is WP0 / the user pasting in-app rules). It treats every constant as data and propagates `Confidence`.
- Build the player→position crosswalk (that is WP0 `crosswalk.py` + committed `data/static/`). It *consumes* `Player.position` and spot-checks it (R8).
- Pick scorelines (WP3), simulate the bracket (WP5), or assemble/contrarian-weight the final `Entry` (WP6). It exposes ranked picks + diagnostics; strategy decides final inclusion.
- Model assists or other player markets (`ScoringRules.assists_count` default 0 → goals only, unless config says otherwise).

---

## 2. Inputs / Outputs (contract types)

**Inputs (consumed):**

- [`ScoringRules`](../03-data-contracts.md#2-the-objective-scoringrules-scoringpy) — specifically `topscorers: dict[Phase, TopscorerPhase]` (`.count`, `.per_goal[Position]`) and `assists_count`. Each is a `RuleValue` carrying `Confidence`.
- [`Player`](../03-data-contracts.md#3-teams-fixtures-players-schemaspy--crosswalkpy) (with `position`, `position_source`, `is_penalty_taker`, `is_set_piece_taker`, `team`).
- [`Match`](../03-data-contracts.md#3-teams-fixtures-players-schemaspy--crosswalkpy) / [`FixtureDraw`](../03-data-contracts.md#3-teams-fixtures-players-schemaspy--crosswalkpy) — to enumerate a team's matches in the phase.
- [`OddsSnapshot`](../03-data-contracts.md#4-odds--match-probabilities-schemaspy) containing `OddsQuote` with `market == MarketKey.SCORER_ANYTIME` (PRIMARY).
- [`ScoreGrid`](../03-data-contracts.md#4-odds--match-probabilities-schemaspy) per match (from WP2) → derives **advancement probability** (for KO phases) and is the EV-consistent source of per-match scoring rates if needed.
- FBref-derived club xG/90 + minutes proxy (FALLBACK) — supplied by WP1 as a typed loader; this package defines the *shape* it needs (see new contract in [§7](#7-key-open-decisions-to-research)).
- [`Phase`](../03-data-contracts.md#1-enums-enumspy), [`Position`](../03-data-contracts.md#1-enums-enumspy), [`Confidence`](../03-data-contracts.md#1-enums-enumspy), [`MarketKey`](../03-data-contracts.md#1-enums-enumspy) enums.

**Outputs (produced):**

- `list[`[`TopscorerPick`](../03-data-contracts.md#5-the-entry-schemaspy--the-deliverable)`]` (length == `ScoringRules.topscorers[phase].count`), each with `phase`, `player`, `expected_goals`, `expected_points`.
- **Package-local diagnostics** (NOT contracts — internal `types.py`): a fuller `PlayerGoalEstimate` ranking table (all candidates, both backends, the value flag), and an `EdgeReport` listing the high-value DEF/MID penalty-takers, for the human sanity panel and tests. Provenance (`source`, backend used, `Confidence`) travels on the diagnostics; if a future need arises, propose adding `provenance`/`source_backend` to `TopscorerPick` via an Open-contract note (see [§7](#7-key-open-decisions-to-research)).

---

## 3. Public interface

`interface.py` — the Protocol other packages depend on (WP6 imports this, indifferent to backend):

```python
class TopscorerSelector(Protocol):
    def select(
        self,
        phase: Phase,
        candidates: Sequence[Player],
        fixtures: FixtureDraw,
        grids: Mapping[str, ScoreGrid],          # match_id -> grid (advancement / per-match rates)
        odds: Mapping[str, OddsSnapshot] | None,  # match_id -> snapshot (SCORER_ANYTIME); None => fallback only
        rules: ScoringRules,
    ) -> list[TopscorerPick]: ...                 # len == rules.topscorers[phase].count, EV-ranked desc
```

Goal-estimation Protocol (two backends behind one interface — mirrors WP2's primary/fallback design):

```python
class GoalRateEstimator(Protocol):
    def per_match_goal_rate(self, player: Player, match: Match,
                            odds: OddsSnapshot | None) -> GoalEstimate: ...
    # GoalEstimate: expected_goals_in_match: float, backend: Literal["market","fbref_xg"], confidence: Confidence
```

Key internal functions (illustrative signatures, `service.py`):

```python
def devig_anytime_scorer(quote: OddsQuote) -> dict[str, float]: ...
#   multiplicative de-vig of YES/NO anytime-scorer odds -> calibrated P(player scores >=1 in match)

def p_score_to_expected_goals(p_score: float, *, lam_team: float | None = None) -> float: ...
#   invert P(>=1 goal)=1-exp(-lam_player) -> lam_player (player E[goals/match]); see §4 gotcha

def expected_matches_in_phase(team: TeamRef, phase: Phase, fixtures: FixtureDraw,
                              grids: Mapping[str, ScoreGrid]) -> float: ...
#   GROUP -> count of remaining scheduled group matches (≈3); KO -> sum of P(team reaches/plays round r)

def expected_phase_goals(player: Player, phase: Phase, ...) -> float: ...
def expected_points(player: Player, phase: Phase, e_goals: float, rules: ScoringRules) -> float: ...
#   = e_goals * rules.topscorers[phase].per_goal[player.position].value

def edge_report(ranking: Sequence[PlayerGoalEstimate], rules: ScoringRules) -> EdgeReport: ...
#   flags DEF/GK + MID penalty/set-piece takers on favorites whose EV beats top ATT picks
```

`config.py` — `pydantic-settings` `TopscorersSettings` (+ `@lru_cache get_settings()`): fallback toggle, `max_candidates_per_team`, minutes-proxy assumptions, edge-flag thresholds, `strict_provisional` (refuse vs warn on provisional rules). `errors.py` — `TopscorerError` base; `MissingScorerOddsError`, `PositionUnverifiedError`, `ProvisionalRuleError`, `NoCandidatesError`. No silent failures.

---

## 4. Key implementation notes

- **THE EDGE is a math consequence of the LOCKED ratio.** Topscorer position **ratio = 4 : 2 : 1** (DEF/GK : MID : ATT per goal) is **LOCKED** and stable across every edition/source ([01-research-brief §1](../01-research-brief.md)). So a DEF who scores at ~half the rate of a star ATT still has **2× the EV**. Penalty-takers and set-piece scorers are the realistic DEF/MID goal sources; combined with high advancement probability (group-winning favorites get more matches), they dominate EV and are crowd-under-picked. This package's whole reason to exist is to make that ranking visible and pick it.
- **PRIMARY backend — de-vig anytime-scorer:** anytime-goalscorer is a two-outcome (YES/NO) market; over-round ≈ a few %. Use **multiplicative de-vig** (LOCKED method choice, [§4 research-brief](../01-research-brief.md); penaltyblog's own test found it ~best, RPS 0.19724). Wrap [`pb.implied`](../01-research-brief.md) where applicable, or do the 2-outcome normalization directly. The de-vigged value is `P(player scores ≥1 in match)`.
- **`P(≥1)` → `E[goals/match]` gotcha:** under a Poisson player-goal model, `P(scores ≥1) = 1 - exp(-λ_player)` ⇒ `λ_player = -ln(1 - p)`. **Scorito counts every goal, not just first**, so EV must use `λ_player` (expected goals), NOT `p_score`. Using `p_score` directly **understates** prolific scorers and **flattens** the ranking — a correctness trap. *(Confidence: medium — the anytime market prices "≥1", the multi-goal tail is modeled, not observed; sensitivity-test the `-ln(1-p)` step in [§6](#6-suggested-validation--tests).)*
- **Fixture / advancement weighting:**
  - **GROUP:** `E[matches] ≈` number of that team's remaining scheduled group matches (3 at the start). Read from `FixtureDraw`, do not hardcode 3 (handles mid-phase re-runs).
  - **KO:** `E[matches in round r] = P(team plays round r)`, derived from WP2 `ScoreGrid`-based standings/advancement (WP2 `standings.py` + WP5 MC where available). For the deferred per-round re-selection, once a round's fixtures are fixed, `P(plays) = 1` for the drawn teams and the estimate sharpens.
- **FALLBACK backend — FBref club xG via `soccerdata`:** Understat and penaltyblog's `FBRef`/`Understat` scrapers are **European-domestic-leagues only — NOT the World Cup** ([01-research-brief §3](../01-research-brief.md)). For player-level xG use **`soccerdata` (lists `INT-World Cup`)** or club-season FBref xG/90 as a strength proxy. Scrapers are third-party-HTML fragile → WP1 owns the pull + cache; this package consumes a recorded fixture. Combine `club_xg_per_90 × expected_minutes_in_phase / 90` for `E[goals]`; mark such estimates `Confidence.PROVISIONAL`. **The xG proxy is a club-form proxy for international scoring — explicitly weaker than the market; only used to rank players the market doesn't quote.**
- **Position is the highest-stakes input (R8).** A position mis-map flips EV (DEF goal ≤4× ATT). Consume `Player.position`/`position_source` from the WP0 crosswalk; if `position_source == PROVISIONAL` and `strict_provisional`, raise `PositionUnverifiedError`. Ship a **spot-check fixture** asserting positions for the flagged penalty-taking defenders/mids (the picks that actually swing the slate).
- **Count from config, never assumed.** `ScoringRules.topscorers[phase].count` — group is **DISPUTED 4 vs 6** ([01-research-brief §1](../01-research-brief.md), R1). The selector returns exactly `count` picks; the ranking table is computed for all candidates so flipping the count re-slices with no recompute.
- **Per-goal scale is the most strategically-loaded DISPUTED param** (group 32/16/8 vs 64/32/16 — a **2× swing**). EV magnitudes shift, but because the **4:2:1 ratio is stable, the relative ranking and THE EDGE are robust** to the absolute scale. Tests must assert ranking stability across both candidate scales (it is the ratio, not the level, that drives selection). *(Confidence: per-goal level PROVISIONAL/DISPUTED; ratio LOCKED.)*
- **Provenance & no silent failure:** every estimate records `backend` + `Confidence`; missing odds for a candidate falls back (logged via `structlog`) rather than dropping the player silently; a candidate with no estimate from either backend is surfaced, not hidden.

---

## 5. Acceptance criteria (checkable by the overnight loop)

1. `select(...)` returns exactly `ScoringRules.topscorers[phase].count` `TopscorerPick`s, sorted by `expected_points` descending, for any phase — count driven by config (parametrized test over count ∈ {4, 6}).
2. **EV = expected_goals × per_goal[position]** holds exactly per pick: `pick.expected_points == pick.expected_goals * rules.topscorers[phase].per_goal[pick.player.position].value` (within float tol).
3. **Position comes from the crosswalk** and a spot-check fixture asserts the correct `Position` for the flagged penalty-taking DEF/MID candidates (R8 guard).
4. **THE EDGE is demonstrable:** on a constructed fixture where a penalty-taking DEF/MID on a group-winning favorite has lower goal rate but higher EV than a star ATT, that player ranks **above** the striker and appears in `EdgeReport`. Holds for **both** candidate per-goal scales (4:2:1 and 64/32/16) — proves robustness to the DISPUTED level.
5. **Market primary, FBref fallback:** with `SCORER_ANYTIME` odds present, backend == `"market"`; with odds `None`/absent for a player, backend == `"fbref_xg"` and the pick still has a finite `expected_goals` (no crash, logged fallback).
6. **`P(≥1) → E[goals]` correctness:** for a player with de-vigged `p_score`, `expected_goals_in_match == -ln(1 - p_score)` (single-match group case), not `p_score`.
7. **Per-phase re-selection:** calling `select` for `R16`/`QF`/etc. with that round's fixtures/grids produces a slate without re-touching group state (statelessness test).
8. **Provisional gate:** with `strict_provisional=True` and a provisional `per_goal`/`count` or `position_source`, the call raises the typed error; with `False`, it logs a loud warning and proceeds.
9. Fully offline: the whole suite runs from recorded fixtures with no network, deterministic output.

---

## 6. Suggested validation / tests (recorded fixtures)

- **Fixtures (`tests/fixtures/`):** a recorded `OddsSnapshot` with real-shaped `player_goal_scorer_anytime` quotes for one favorite group match; a small `FixtureDraw` (one group); a `ScoreGrid` set; a `ScoringRules` instance loaded from a test `scoring_rules.yaml` with **both** candidate per-goal scales; a recorded FBref xG/minutes table (the WP1-owned fallback shape) for players the market doesn't quote; a `Player` set including ≥1 penalty-taking DEF, ≥1 set-piece MID, and ≥2 star ATTs.
- **Unit:** `devig_anytime_scorer` over-round removed and outcomes normalized; `p_score_to_expected_goals` matches `-ln(1-p)` and is monotone; `expected_matches_in_phase` returns ≈3 for a fresh group and `P(plays)` for a KO grid; `expected_points` exact multiplication; `select` honors `count` and sort order.
- **Edge (golden) test:** assert the penalty-taking DEF outranks the star ATT and is in `EdgeReport`, under **both** per-goal scales — the core thesis guard.
- **Backend-switch test:** same player with vs without odds → `"market"` vs `"fbref_xg"` backend, both finite.
- **Spot-check test:** parametrized assertion on `Position` for the flagged real-world penalty-taking defenders/mids (R8).
- **Sensitivity panel (informational):** rank correlation of the slate across per-goal scales and across the `p_score → λ` choice — report, do not gate, so the implementation agent can see robustness.
- **Offline guarantee:** a network-blocking fixture (monkeypatched httpx / no client) — the suite must pass with zero network.

---

## 7. Key OPEN decisions to research (mark LOCKED vs OPEN)

- **LOCKED:** position ratio **4:2:1** (DEF/GK:MID:ATT); multiplicative de-vig; market = primary / FBref-xG = fallback; per-phase re-selection (deferring KO slates is a structural edge); count & per-goal levels are read from `ScoringRules`, never hardcoded.
- **OPEN — `count` (group 4 vs 6) & per-goal level (32/16/8 vs 64/32/16):** DISPUTED ([01-research-brief §1](../01-research-brief.md), R1). Resolve via the in-app rules (user paste / Playwright). *Tradeoff:* count changes slate size; per-goal level changes EV magnitude but **not** ranking (ratio stable). Package is robust by construction (config-driven) — no code change on resolution.
- **OPEN — `P(≥1) → E[goals]` conversion:** is `λ = -ln(1-p)` the right model, or should multi-goal mass be calibrated to the team total via the `ScoreGrid` (player share of team λ)? *Tradeoff:* `-ln(1-p)` is simple and per-player; the team-share approach is grid-consistent but needs a per-player goal-share prior. Recommend `-ln(1-p)` for MVP, grid-share as upside. *(Confidence: medium.)*
- **OPEN — expected-minutes proxy for the fallback:** flat 90' for nailed-on starters vs an availability/rotation discount vs API-Football lineups (dropped from MVP, [01-research-brief §3](../01-research-brief.md)). *Tradeoff:* simplicity vs accuracy; minutes only matter for the fallback (non-quoted players), so keep it simple for MVP.
- **OPEN — `is_penalty_taker` / `is_set_piece_taker` provenance:** these drive THE EDGE flagging but are PROVISIONAL on `Player`. Source: Wikipedia/Transfermarkt/qualitative + OpenRouter-assisted extraction, committed to `data/static/`. *Tradeoff:* manual curation cost vs the size of the edge. Owned by WP0 crosswalk; this package consumes + spot-checks.
- **OPEN — contrarian/ownership layer:** Scorito publishes **no** crowd-pick data ([01-research-brief §5](../01-research-brief.md)). "Under-picked" is a *qualitative* assumption (crowd over-picks star strikers). *Tradeoff:* THE EDGE rests on this; treat the contrarian flag as fragile, keep it a diagnostic, let WP6 decide weighting. **OPEN per [risk register R-OBJ].**
- **OPEN-contract note (for WP0):** propose adding `source_backend: Literal["market","fbref_xg"]` and `provenance: list[str]` / `confidence: Confidence` to `TopscorerPick` so WP6/audit can see backend + trust without re-deriving. Until accepted, this travels on package-local diagnostics only (do not silently diverge from contracts).

---

## 8. MVP vs upside split

**MVP (ships by 2026-06-11, group slate):**

- Market-primary de-vig of `SCORER_ANYTIME` → `λ_player` → group `E[goals] = λ × remaining_group_matches`.
- FBref-xG fallback (flat-minutes proxy) for players the market doesn't quote.
- `expected_points = E[goals] × per_goal[position]`, ranked, top-`count` (config-driven) `TopscorerPick`s for `Phase.GROUP`.
- `EdgeReport` surfacing high-value DEF/MID penalty/set-piece takers on favorites; ratio-robust ranking; R8 position spot-check; provisional gate; full offline test suite.

**Upside (post-deadline / per round):**

- Per-round KO re-selection driven by WP5 MC advancement probabilities (the deferred-pick structural edge) — interface already supports it; richer KO `E[matches]` is the upside work.
- Grid-consistent player-goal-share model (player λ as a share of team λ from the `ScoreGrid`) replacing the standalone `-ln(1-p)`.
- Better minutes/rotation/availability proxy (optionally API-Football live lineups during knockouts, [01-research-brief §3](../01-research-brief.md)).
- Quantified contrarian/ownership leverage if any crowd signal becomes available (currently qualitative only).
- Multi-bookmaker consensus de-vig + late-refresh of scorer odds near the deadline.
