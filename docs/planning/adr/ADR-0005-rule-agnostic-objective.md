# ADR-0005 — Rule-agnostic objective config + provisional gate

**Status:** Proposed (the config is now populated with **verified** values)

**Context:** The scoring rules ARE the objective function. At planning time they were unverified and
sources disagreed (group exact/toto, topscorer scale, count, stacking). On 2026-06-09 the user pasted the
in-app rules and they are now verified, but keeping the objective as data (per-round KO values, future
editions) remains valuable, and the gate prevents ever silently optimizing the wrong objective.

**Decision:** Every scoring constant lives in [`config/scoring_rules.yaml`](../../../config/scoring_rules.yaml)
as a `RuleValue {value, source, note}`. The optimizer calls `ScoringRules.assert_verified(used_paths)` and,
in `--strict-rules`, **refuses to run** if any value the active objective depends on is `provisional`.
Field paths are dotted strings validated against a `KNOWN_RULE_PATHS` registry.

**Consequences:** Flipping a value to `verified` is a data edit, not code; the EV step (WP3/WP4) is
parameterized over stack/closeness/per-round values so it recomputes with zero code change. Slight upfront
indirection vs hardcoding. Now that values are verified, the group run uses `--strict-rules`.

**Alternatives:** Hardcode constants (the single biggest correctness risk pre-verification); config without
a gate (allows silent provisional runs).
