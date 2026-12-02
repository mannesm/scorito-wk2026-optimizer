# ADR-0009 — Swappable objective; default E[points], P(win)/expected-rank as upside

**Status:** Proposed

**Context:** The user targets a large public pool and wants P(win). But the national pool is 1M+ with tiered
top-N prizes, where literal P(finish 1st) is near-hopeless and demands extreme variance; Clair & Letscher
(2007) show expected-return (modeling opponents + prize-sharing) beats expected-score, but Scorito publishes
no ownership data (so a field model rests on qualitative crowd signals only). The objective genuinely depends
on pool/subleague context that may change per round.

**Decision:** Make the objective a swappable function in WP6: `ev_points` (default, MVP core), `expected_rank`
/ `p_win` (upside, via a field-simulation Monte Carlo with Common Random Numbers + a qualitative ownership
model). Ship the group entry on `ev_points`; layer contrarian leverage post-deadline once the pool target is
confirmed.

**Consequences:** Always a defensible shippable entry; the strategy can be tuned (national → mild leverage;
small subleague → aggressive) without touching the model. The contrarian results are explicitly fragile
(unmeasured field) and labeled as such.

**Alternatives:** Hardcode E[points] (leaves win-equity on the table in small leagues); hardcode aggressive
contrarian (reckless in a 1M field with no ownership data).
