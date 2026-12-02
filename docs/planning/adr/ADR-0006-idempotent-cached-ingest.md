# ADR-0006 — Idempotent cached parquet ingest (network isolation)

**Status:** Proposed

**Context:** The Odds API charges per call; scrapers are fragile; modeling/decision packages must be
deterministic and testable offline; overnight worktrees must not each re-pull (and re-burn credits).

**Decision:** All network/IO lives in WP1 (`scorito_data`). Raw responses are cached to parquet keyed by
`source + params + date`; the cache is **write-once** for odds snapshots (never auto-refetch). Modeling
packages depend only on contracts + cached data, never live network. Tests replay from recorded fixtures.

**Consequences:** Reproducible, cheap, offline-testable; one place to handle rate limits/budget guards.
Cache invalidation is explicit (a `refresh` command), which is the intended behavior for the late-refresh pass.

**Alternatives:** Per-package live pulls (non-deterministic, credit-burning, untestable); in-memory only (no audit).
