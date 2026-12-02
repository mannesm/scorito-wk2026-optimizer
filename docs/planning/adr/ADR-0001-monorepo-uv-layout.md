# ADR-0001 — Monorepo, uv, Python 3.13, `packages/` layout

**Status:** Proposed

**Context:** The build is parallelized across many agents in git worktrees, which favours a
`uv` + `packages/<name>/` monorepo with `pydantic-settings`, `structlog`, `pytest`. penaltyblog needs Python 3.10–3.14.

**Decision:** One `uv` workspace; each work package is a member at `packages/<name>/src/scorito_<name>/`
with `__init__/interface/config/service/types/schemas/errors/dependencies`. Python 3.13. Ruff + pyright +
pytest at the root. Import prefix `scorito_`.

**Consequences:** Per-package `uv run pytest packages/<name>` works in isolation (good for worktrees);
shared dev tooling pinned once; consistent with the user's muscle memory. Slightly more boilerplate than a
flat package.

**Alternatives:** Single flat package (simpler, but couples parallel agents); Poetry (team uses uv); src-less
layout (weaker import hygiene).
