# WP0 — Contracts (`scorito_contracts`)

**Tier:** foundation · **Deadline relevance:** Shared upstream blocker — every other package imports it; nothing compiles until it lands, so it is sequenced first and must be green before WP1–WP8 start. · **Depends on:** none (pure-stdlib + pydantic; no heavy deps, no network)

> Status: PROVISIONAL where marked; the contract *interfaces* are LOCKED for parallel work per
> [03-data-contracts](../03-data-contracts.md). This WP **implements** that document as real Pydantic v2.
> House conventions from [00-decision-log](../00-decision-log.md): `uv` + Python 3.13, per-package
> `__init__/interface/config/service/types/schemas/errors/dependencies` layout, `pydantic-settings`,
> `structlog`, `pytest`. The single biggest design point of this package is the **rule-agnostic objective
> config + refuse-to-run-on-provisional gate** (risk R1, ADR-0005). See
> [02-repo-skeleton](../02-repo-skeleton.md) for where this package sits.

---

## 1. Scope — does / does NOT

**Does**

- Implement every type in [03-data-contracts](../03-data-contracts.md) as Pydantic v2:
  - **Enums** (`enums.py`): `Position`, `Phase`, `Confidence`, `MarketKey`, `Region`, `GridSource`.
  - **Objective** (`scoring.py`): `RuleValue`, `MatchPhasePoints`, `TopscorerPhase`, `ScoringRules`,
    with the provisional-gate methods `provisional_fields(used)` and `assert_verified(used, strict)`.
  - **Teams/fixtures/players** (`schemas.py`): `TeamRef`, `Match`, `FixtureDraw`, `Player`.
  - **Odds/probabilities** (`schemas.py`): `OddsQuote`, `OddsSnapshot`, `DevigResult`, `ScoreGrid`
    (with derived helpers `home_draw_away()`, `p_over(t)`, `p_exact(h,a)`, `p_result()`).
  - **Entry** (`schemas.py`): `ScorelinePick`, `TopscorerPick`, `ChampionPick`, `Entry`.
  - **Validation returns** (`schemas.py` or `results.py`): `CalibrationReport`, `RuleScoringResult`.
- Ship `config/scoring_rules.yaml` (research best-guess defaults, **every value `provisional` by
  default**, disputed values documented inline) + a loader (`load_scoring_rules(path) -> ScoringRules`)
  - round-trip dump (`dump_scoring_rules(rules) -> dict/yaml`).
- Ship the **team + player crosswalk** loaders (`crosswalk.py`) over committed static CSVs in
  `data/static/` (`team_crosswalk.csv`, `player_crosswalk.csv`, `positions.csv`), exposing
  `resolve_team(name) -> TeamRef` and `resolve_player(...) -> Player` (+ batch + reverse-by-iso3).
- Ship `pydantic-settings` `BaseSettings` + `@lru_cache get_settings()` in `settings.py`, reading `.env`
  (`ODDS_API_KEY`, `API_FOOTBALL_KEY`, `LLM_API_KEY`, `LLM_BASE_URL`, plus the LLM extras the house
  convention names: `LLM_PROVIDER_NAME`, `LLM_DEFAULT_HEADERS`), `extra="ignore"`.
- Ship the **custom exception hierarchy** (`errors.py`) and a `structlog` setup helper.
- Define the `Provenance` notion (source + confidence) that every objective-feeding value carries
  (realized via `RuleValue.source` / `position_source` etc.; a standalone `Provenance` model is OPEN, see §7).

**Does NOT**

- No heavy deps: **no pandas, no penaltyblog, no httpx, no numpy** in this package (CSV via stdlib
  `csv`; YAML via `pyyaml`, the one allowed light dep). Keeping it dep-light is LOCKED — it is the only
  hard cross-package dependency and must import in milliseconds in every test.
- No network calls, no API clients (those live in [WP1 data](../02-repo-skeleton.md)).
- No de-vig math, no λ/μ inversion, no Dixon-Coles, no Monte Carlo (WP2/WP5). `ScoreGrid` here is a
  *container with read-only derived helpers*, not a solver.
- Does **not** build the crosswalk CSVs from scratch (the LLM+fuzzy generation of `player_crosswalk.csv`
  is a WP1/data-prep concern); WP0 *consumes and validates* whatever static CSVs are committed, and ships
  a small hand-curated seed so its own tests pass offline.
- Does not decide the disputed scoring numbers — it makes them *data* and *gates* on their confidence.

---

## 2. Inputs / Outputs

This package produces the contract vocabulary; it consumes only files on disk.

**Inputs (files, not contract types)**

- `config/scoring_rules.yaml` — the objective as data → parsed into `ScoringRules`.
- `data/static/team_crosswalk.csv`, `data/static/player_crosswalk.csv`, `data/static/positions.csv` —
  static join tables → parsed into `TeamRef` / `Player`.
- `.env` (gitignored) / process env → `Settings`.

**Outputs (contract types produced — every name below is from [03-data-contracts](../03-data-contracts.md))**

- Enums: `Position`, `Phase`, `Confidence`, `MarketKey`, `Region`, `GridSource`.
- Objective: `RuleValue`, `MatchPhasePoints`, `TopscorerPhase`, `ScoringRules`.
- Identity/fixtures: `TeamRef`, `Match`, `FixtureDraw`, `Player`.
- Odds/probabilities: `OddsQuote`, `OddsSnapshot`, `DevigResult`, `ScoreGrid`.
- Entry: `ScorelinePick`, `TopscorerPick`, `ChampionPick`, `Entry`.
- Validation: `CalibrationReport`, `RuleScoringResult`.
- Config: `Settings` + `get_settings()`.
- Errors: `ScoritoError` + subclasses (§3).

**Consumed by:** WP1 (`Settings`, `TeamRef`, `Match`, `OddsSnapshot`, `Player`, crosswalk),
WP2 (`Match`, `OddsSnapshot`, `DevigResult`, `ScoreGrid`, `GridSource`), WP3 (`ScoreGrid`, `ScoringRules`,
`ScorelinePick`), WP4 (`Player`, `Position`, `ScoringRules`, `TopscorerPick`), WP5 (`ScoreGrid`,
`FixtureDraw`, `ChampionPick`), WP6 (`Entry` + all picks + `ScoringRules`), WP7 (`CalibrationReport`,
`RuleScoringResult`, `ScoringRules`). i.e. **all of them.**

---

## 3. Public interface

Concise signatures (illustrative; the implementing agent owns bodies). Reference types are from the
contracts doc — **do not invent parallel types.**

```python
# settings.py
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    odds_api_key: str | None = None          # ODDS_API_KEY (env-aliased)
    api_football_key: str | None = None      # API_FOOTBALL_KEY
    llm_api_key: str | None = None           # LLM_API_KEY (OpenRouter)
    llm_base_url: str = "https://openrouter.ai/api/v1"   # LLM_BASE_URL
    llm_provider_name: str = "openrouter"    # LLM_PROVIDER_NAME
    llm_default_headers: dict[str, str] = {} # LLM_DEFAULT_HEADERS
    config_dir: Path = Path("config")
    static_dir: Path = Path("data/static")

@lru_cache
def get_settings() -> Settings: ...

# scoring.py — the objective + the R1 gate (the most important interface in the repo)
def load_scoring_rules(path: Path | None = None) -> ScoringRules: ...
def dump_scoring_rules(rules: ScoringRules) -> dict: ...    # round-trip back to yaml-able dict

class ScoringRules(BaseModel, frozen=True):
    # ... fields exactly per 03-data-contracts §2 ...
    def provisional_fields(self, used: set[str]) -> list[str]: ...
    def assert_verified(self, used: set[str], strict: bool = True) -> None: ...
    #   strict=True  -> raise ProvisionalRuleError listing the provisional fields in `used`
    #   strict=False -> structlog.warning(...) and continue (configurable per ADR-0005)

# crosswalk.py
class Crosswalk:
    @classmethod
    def load(cls, static_dir: Path | None = None) -> "Crosswalk": ...
    def resolve_team(self, name: str) -> TeamRef: ...        # raises UnknownTeamError on miss
    def resolve_team_by_iso3(self, iso3: str) -> TeamRef: ...
    def resolve_player(self, name: str, team: str | TeamRef) -> Player: ...  # raises UnknownPlayerError
    def teams(self) -> list[TeamRef]: ...

# ScoreGrid derived helpers (computed, not stored) — schemas.py
class ScoreGrid(BaseModel, frozen=True):
    # ... fields per 03-data-contracts §4 ...
    def home_draw_away(self) -> tuple[float, float, float]: ...
    def p_over(self, line: float) -> float: ...
    def p_exact(self, h: int, a: int) -> float: ...
    def p_result(self) -> dict[str, float]: ...   # {"home":..,"draw":..,"away":..}

# errors.py
class ScoritoError(Exception): ...
class ConfigError(ScoritoError): ...
class ProvisionalRuleError(ConfigError):           # raised by assert_verified(strict=True)
    def __init__(self, fields: list[str]): ...
class CrosswalkError(ScoritoError): ...
class UnknownTeamError(CrosswalkError): ...
class UnknownPlayerError(CrosswalkError): ...
class SchemaValidationError(ScoritoError): ...     # wraps pydantic ValidationError at load boundaries
```

`assert_verified(used)` is the heart of risk-R1 mitigation: callers pass the **set of rule field paths
they actually read** (e.g. `{"match.GROUP.exact", "topscorers.GROUP.per_goal.ATT", "champion_bonus"}`),
and the gate refuses to run (or warns) if any are `PROVISIONAL`. The "which fields am I using" set is
produced by the optimizer packages (WP3/WP4/WP6), so the **field-path naming convention is a contract**
this WP must define and document (see §7, OPEN).

---

## 4. Key implementation notes

Concrete facts pulled from [01-research-brief](../01-research-brief.md); confidence cited where the
objective depends on a disputed value.

- **Pydantic v2 idioms.** `frozen=True` for everything that flows between packages (immutability is a
  contract design rule); use `model_config = ConfigDict(frozen=True)` or class kwargs. Probabilities are
  `float` constrained to `[0,1]`; scores are `int >= 0` — encode with `Annotated[float, Field(ge=0, le=1)]`
  / `Field(ge=0)`. Use `field_validator`/`model_validator` for cross-field invariants (e.g. `DevigResult`
  `p_home+p_draw+p_away ≈ 1`; `ScoreGrid.matrix` is `(max_goals+1)²` and sums to ~1 within tolerance).
- **Team identity is ISO-3166-1 alpha-3** (`NLD`, `USA`); names are display-only, resolved via crosswalk.
  `TeamRef.iso3` is the canonical key; `martj42_name` is the exact join string. Per the brief, **martj42
  team columns use CURRENT names; the venue `country` column uses HISTORICAL name** — `former_names.csv`
  reconciliation lives in WP1, but `TeamRef` must carry both `martj42_name` and optional `elo_name`
  because the Elo dataset uses different strings and ends 2025-12-13 (needs its own crosswalk column).
- **`scoring_rules.yaml` defaults — every value `provisional`, disputed ones documented.** Seed with the
  research best guesses and a `note` citing the source/dispute. Disputed values to encode with care
  (from brief §1, the #1 blocker):
  - Group match exact/toto: **45/30 vs 90/60** (EK2024 was 90/60). The exact:toto **ratio ≈1.5:1 is stable**
    (medium-high) so relative scoreline picks are robust; absolute scale is `provisional`.
  - Topscorer group per-goal **DEF/MID/ATT** = `32/16/8` vs `64/32/16` (**2× swing on the most
    strategically-loaded param**; low confidence on absolute, the **4:2:1 position ratio is LOCKED** and
    stable across editions — encode the ratio as the trustworthy part).
  - Topscorer **count (group)** = `4 per phase` vs `6 group / 4 per KO` (disputed; default 4 with a note).
  - `exact_and_toto_stack` default `0.0` (take the higher — "not-stack" inferred, medium).
  - `closeness_tier` default `None` (one uncorroborated source mentions a 1/1.5/3 closeness scheme).
  - Standings: `25/position, max 100/group` vs a progression ladder (disputed) — encode the per-position
    value, note the alternative mechanic.
  - KO multipliers `×1.5/×2/×2.5/×3` for R16/QF/SF/F — *progression agreed*, the base it multiplies is
    disputed (tracks the 45/30-vs-90/60 conflict). Encode per-phase `MatchPhasePoints` so the multiplier
    is materialized as concrete per-phase numbers, not a separate factor.
  - `champion_bonus` ≈ **250** (medium-high, consistent across sources incl. EK2024, possibly rescaled).
  - **LOCKED facts** to bake in non-disputed: 6 phases (`groepsfase + 5 finalerondes`); knockout counts
    **120 min incl. extra time, penalty shootouts do NOT count**; group deadline **Thu 11 June 2026 21:00
    CET**. Deadline lives in `config/tournament_2026.yaml` (WP1/skeleton), not here, but document the cross-ref.
- **`Phase` has 6 members** (`GROUP, R32, R16, QF, SF, FINAL`) — note the 2026 format adds **R32** (48
  teams → top-2 + 8 best thirds → Round of 32). `ScoringRules.match` / `.topscorers` are keyed by `Phase`;
  validators should require all 6 keys present (or document partial-population policy).
- **`MarketKey` mirrors The Odds API** market strings exactly (`h2h`, `h2h_3_way`, `totals`, `spreads`,
  `btts`, `player_goal_scorer_anytime`) so WP1/WP2 can map raw API JSON without translation. **No
  correct-score market exists** — there is deliberately no `CORRECT_SCORE` key; scorelines are modeled,
  not quoted. `DevigResult` carries `p_over_2_5` (the one O/U line the brief commits to).
- **`ScoreGrid` is the universal artifact** returned by `MatchProbabilityProvider` (WP2). WP0 owns only
  the container + derived read helpers. `source: GridSource` (`MARKET` primary / `HISTORY` fallback /
  `BLEND`) and `provenance: list[str]` (bookmakers / model+params) for audit. `rho` is nullable here
  because the fixed-ρ decision (≈ −0.13, fixed globally; **do not free ρ per match**, R7) is enforced in
  WP2, not the contract.
- **Crosswalk loaders** use stdlib `csv` only. `resolve_team` should accept The-Odds-API display names,
  martj42 names, and Wikipedia names → one `TeamRef`; build an internal alias index (lowercased, stripped).
  Player resolution is `(name, team)`-scoped because names collide across squads. **Position is high-stakes
  (R8): a DEF goal can be ~4× an ATT goal**, so `Player.position` defaults `position_source=PROVISIONAL`
  and `positions.csv` should carry a confidence column; mis-mapping flips EV — surface a `provisional`
  count in a load summary.
- **Settings**: `pydantic-settings` `BaseSettings`, `env_file=".env"`, `extra="ignore"`, `@lru_cache`
  `get_settings()`. Keys are `None`-able so offline tests and the deadline-critical group path (which can
  run on free-tier odds only) don't crash when a paid key is absent — **no silent failures**, but absence
  of an optional key is a documented degradation, not a crash.
- **structlog**: JSON renderer, a `configure_logging()` helper + `trace_id` binding convention (house
  standard); no Prometheus here (optional, lives where metrics are emitted).
- **No silent failures**: every load boundary (yaml, csv, env) wraps `pydantic.ValidationError` /
  `FileNotFoundError` into a typed `ScoritoError` subclass with the offending path/field in the message.

---

## 5. Acceptance criteria (checkable by the overnight loop)

1. `uv run python -c "import scorito_contracts as c; c.__all__"` succeeds; **all contract types import**
   from the package root (one public API via `__all__`).
2. `pytest packages/contracts` is green; package has **zero heavy deps** — `uv pip show pandas penaltyblog
   numpy httpx` returns nothing for this package's resolved env (or a test asserts these modules are not
   importable transitively from `scorito_contracts`).
3. **`assert_verified()` raises `ProvisionalRuleError` on provisional** — given the shipped
   `scoring_rules.yaml` (all-provisional) and a non-empty `used` set, `strict=True` raises and the error
   lists the provisional field paths; `strict=False` warns (captured) and returns `None`. A second test
   flips one value to `verified` in a fixture and shows that field no longer triggers the gate.
4. **`scoring_rules.yaml` round-trips**: `dump_scoring_rules(load_scoring_rules(p))` is semantically equal
   to the parsed YAML (value/source/note preserved for every `RuleValue`); load → dump → reload is idempotent.
5. **Crosswalk `resolve_team` / `resolve_player` work on a fixture**: resolves at least
   `Netherlands→NLD`, `USA/United States→USA`, and one alias (e.g. `Korea Republic` vs `South Korea`) to
   the same `TeamRef`; `resolve_player("<name>", "NLD")` returns a `Player` with a `Position`; unknown
   inputs raise `UnknownTeamError`/`UnknownPlayerError` (no `None`, no silent default).
6. Every `frozen=True` model rejects mutation (a test asserts `model.field = x` raises). Probability
   fields reject out-of-`[0,1]`; score fields reject negatives; `DevigResult`/`ScoreGrid` reject
   non-normalized inputs beyond tolerance.
7. `get_settings()` reads a temp `.env` with the four required keys, ignores extras, and is cached
   (same object on second call).
8. `ruff` + type-check (`pyright`/`mypy`) clean on the package.

---

## 6. Suggested validation / tests (with recorded fixtures)

Offline, no network — this is the easiest package to test deterministically.

- **Fixtures committed under `tests/fixtures/contracts/`:**
  - `scoring_rules.all_provisional.yaml` — copy of the shipped default (the R1 gate fixture).
  - `scoring_rules.one_verified.yaml` — same with `champion_bonus.source: verified` (gate-passes-partially).
  - `team_crosswalk.sample.csv` — ~8 rows incl. an alias collision (`Korea Republic`/`South Korea`,
    `USA`/`United States`) and the three hosts (MEX/CAN/USA).
  - `player_crosswalk.sample.csv` + `positions.sample.csv` — ~6 players spanning all four `Position`
    classes, at least one `position_source=provisional`.
  - `score_grid.sample.json` — a small `4x4` normalized matrix to test `p_exact/p_over/home_draw_away`.
- **Tests:**
  - `test_imports.py` — import every public symbol; assert `__all__` completeness; assert no heavy deps.
  - `test_scoring_gate.py` — the R1 acceptance criteria (raise / warn / partial-verify), plus a property
    test that `provisional_fields(used) ⊆ used` and equals the set of paths whose `source==PROVISIONAL`.
  - `test_scoring_roundtrip.py` — load→dump→reload idempotence; disputed-value notes preserved.
  - `test_crosswalk.py` — resolve team/player happy + alias + unknown-raises paths; reverse-by-iso3.
  - `test_schemas.py` — frozen mutation rejection; range validators; `ScoreGrid` helper math against the
    sample grid (hand-computed expected values); `DevigResult` sum-to-1 validator.
  - `test_settings.py` — temp `.env`, `extra="ignore"`, `lru_cache` identity, `None`-able optional keys.
- An "offline test" here = pure CPU, reads only committed fixtures; total runtime well under a second so it
  can gate the overnight loop cheaply.

---

## 7. Key OPEN decisions to research

- **OPEN — field-path naming convention for `assert_verified(used)`.** What string identifies
  `match[GROUP].exact` vs `topscorers[GROUP].per_goal[ATT]`? Tradeoff: dotted strings (`"match.GROUP.exact"`)
  are simple but stringly-typed and easy to typo in callers; an enum/`Literal` of valid paths is safer but
  couples every caller to a big enum. **Recommendation:** dotted-string paths with a `KNOWN_RULE_PATHS`
  registry the gate validates `used` against (raises `ConfigError` if a caller passes an unknown path), so
  typos fail loudly. The per-package agents (WP3/WP4/WP6) must agree on the exact strings → this WP
  publishes them.
- **OPEN — standalone `Provenance` model vs per-field `source/confidence`.** Contracts §design-rule says
  "every externally-sourced value carries a `Provenance`," but the concrete models inline `source: Confidence`
  - `note: str` (on `RuleValue`) and `position_source` (on `Player`). Tradeoff: a shared `Provenance(source,
  confidence, retrieved_at, url)` is more uniform/auditable but adds nesting to many frozen models.
  **Recommendation:** keep the inline form for the deadline (matches the doc), add an optional
  `Provenance` value-object only if WP1's audit trail needs it; mark as upside.
- **OPEN — `ScoringRules.match` keyed by `Phase` with per-phase materialized numbers vs a base + multiplier.**
  The brief's KO multipliers (`×1.5/×2/×2.5/×3`) are agreed as *progression* but the base is disputed.
  Tradeoff: materializing every phase's exact/toto keeps `ScoringRules` flat and the EV step trivially
  rule-agnostic (preferred), but duplicates the disputed base across 6 phases (one source-of-truth edit
  becomes six). **Recommendation:** materialize per-phase in the YAML (flat, rule-agnostic consumer) and
  add a `derive_knockout_from_base()` helper in the loader so a single base+multiplier edit can regenerate
  all phases — keeps both the flat contract and a single edit point. Mark consumer-facing shape LOCKED,
  generation helper OPEN.
- **OPEN — strict default of `assert_verified`.** ADR-0005 wants refuse-to-run; the deadline reality is the
  rules may still be `provisional` on 11 June. Tradeoff: `strict=True` default = safe but could block the
  only submission; `strict=False` default = ships but risks a wrong objective. **Recommendation:**
  `strict=True` default, with an explicit opt-out (env `SCORITO_ALLOW_PROVISIONAL=1` or CLI flag) that emits
  a loud warning AND stamps the `Entry`/run snapshot as "ran on provisional rules." This is the central R1
  call — flag for the user, not just the agent.
- **LOCKED (from the contracts doc, do not reopen here):** Pydantic v2; `frozen=True` for inter-package
  models; ISO-3166 alpha-3 identity; probabilities `float[0,1]`, scores `int≥0`; `contracts` has no heavy
  deps; the enum membership (`Position`/`Phase`/`Confidence`/`MarketKey`/`Region`/`GridSource`); the field
  set of every model as written in [03-data-contracts](../03-data-contracts.md) (agents may ADD fields via
  an "Open contract decisions" note, must not silently diverge).
- **OPEN — where `CalibrationReport`/`RuleScoringResult` live.** Contracts §6 says they are WP7 *returns*
  but the types are contracts. Tradeoff: putting them in `scorito_contracts` keeps one import surface;
  putting them in `scorito_backtest` keeps the metrics package self-contained. **Recommendation:** define
  them in `contracts` (single vocabulary) since WP6/strategy may also read a `RuleScoringResult`.
- **OPEN — which disputed default to ship.** For each disputed row in brief §1, pick the default and record
  why (e.g. group exact/toto default **90/60** matching EK2024, or **45/30**?). This is a per-package
  research/brainstorm task; the *gate* makes the choice low-risk because nothing runs unverified, but the
  default still shapes the all-provisional sanity output. Mark every shipped number `provisional`.

---

## 8. MVP vs upside split

**MVP — must ship by 2026-06-11 (this is a hard upstream blocker; ship first):**

- All enums, all schema models, `ScoringRules` + `RuleValue` + the **`assert_verified()` gate**,
  `ScoreGrid` derived helpers, `Entry` and all picks, `CalibrationReport`/`RuleScoringResult`.
- `config/scoring_rules.yaml` with all-provisional research defaults + disputed-value notes; loader +
  round-trip.
- `team_crosswalk` + `player_crosswalk` loaders over the committed seed CSVs (enough rows that WP1–WP6 can
  resolve the 48 WC teams; player crosswalk may be a partial seed if WP1 backfills it later).
- `Settings` + `get_settings()`; `errors.py` hierarchy; `structlog` `configure_logging()`.
- Full offline test suite (§6) green; ruff + type-check clean.

**Upside / later (does not block the deadline):**

- `derive_knockout_from_base()` generator helper for KO phase points (single-edit ergonomics).
- `KNOWN_RULE_PATHS` registry + typed path validation for `assert_verified` (start with plain strings).
- Standalone `Provenance` value-object + richer audit fields (`retrieved_at`, `url`).
- `is_penalty_taker`/`is_set_piece_taker` enrichment on `Player` (default `False` is fine for MVP).
- `closeness_tier` / `goal_difference_bonus` / `progression_bonus` machinery beyond the `None` defaults —
  only wire fully once the in-app rules confirm these mechanics exist.
- A `verify-rules` CLI sugar (flip a value provisional→verified by path) — convenience over the manual
  YAML edit; the YAML edit is the MVP path.
