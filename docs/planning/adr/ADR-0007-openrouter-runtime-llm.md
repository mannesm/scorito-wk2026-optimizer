# ADR-0007 — OpenRouter cheap models for runtime LLM; Claude Code for coding agents

**Status:** Proposed

**Context:** The system needs occasional runtime LLM calls (mainly the player-name crosswalk: fuzzy +
LLM disambiguation). The user prefers cheap models (DeepSeek/Qwen) via OpenRouter through an
`httpx` OpenAI-compatible client. The overnight *coding* agents are Claude Code
(separately authenticated).

**Decision:** Runtime LLM calls go through an `httpx` OpenAI-compatible client at OpenRouter
(`LLM_BASE_URL`, `LLM_API_KEY`) with capability profiles (CHEAP default = DeepSeek/Qwen). Used at
build-time for the crosswalk, not on the hot path. The coding agents remain Claude Code.

**Consequences:** Near-zero runtime LLM cost; consistent with house conventions; provider-agnostic env.
Cheap models may need a verification pass on crosswalk output (acceptable — committed + manually reviewed).

**Alternatives:** Use Claude/Opus for runtime (overkill, costly); pure fuzzy matching (misses hard cases);
no LLM (more manual crosswalk effort).
