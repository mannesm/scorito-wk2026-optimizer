# Architecture Decision Records (ADRs)

All **proposed** and overridable by per-package implementation/research agents. Each records a choice
worth remembering with its tradeoffs. Format: Context · Decision · Status · Consequences · Alternatives.

| ADR | Title | Status |
|---|---|---|
| [0001](ADR-0001-monorepo-uv-layout.md) | Monorepo, uv, Python 3.13, `packages/` layout | Proposed |
| [0002](ADR-0002-manual-submission-adapter.md) | Manual fill-sheet submission now; adapter later | Proposed |
| [0003](ADR-0003-market-anchored-primary.md) | Market-anchored λ/μ primary; history fallback | Proposed |
| [0004](ADR-0004-multiplicative-devig.md) | Multiplicative de-vig only | Proposed |
| [0005](ADR-0005-rule-agnostic-objective.md) | Rule-agnostic objective config + provisional gate | Proposed (values now verified) |
| [0006](ADR-0006-idempotent-cached-ingest.md) | Idempotent cached parquet ingest (network isolation) | Proposed |
| [0007](ADR-0007-openrouter-runtime-llm.md) | OpenRouter cheap models for runtime LLM | Proposed |
| [0008](ADR-0008-fixed-global-rho.md) | Fixed global Dixon-Coles ρ (don't free per match) | Proposed |
| [0009](ADR-0009-swappable-objective.md) | Swappable objective; default E[points], P(win) upside | Proposed |
| [0010](ADR-0010-overnight-autonomy-sandbox.md) | Overnight autonomy via sandboxed self-verifying loop | Proposed |
| [0011](ADR-0011-exogenous-factors-market-priced.md) | Weather/heat/altitude/travel are market-priced; not modeled in core | Proposed |
| [0012](ADR-0012-global-joint-simulation-optimizer.md) | Global joint simulation optimizer (the contrarian engine) | Proposed |
| [0013](ADR-0013-data-driven-ownership.md) | Data-driven ownership / the field model | Proposed |
| [0014](ADR-0014-bottom-up-squad-strength.md) | Bottom-up squad-quality strength (topscorer prior + disagreement flag) | Proposed |
