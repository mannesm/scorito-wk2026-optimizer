# ADR-0003 — Market-anchored λ/μ primary; history-trained model is a fallback

**Status:** Proposed

**Context:** The research proposed both a history-trained Dixon-Coles model AND market-odds inversion; a
critic flagged these as competing (not complementary) sources of the same λ/μ. International markets are
thin but still hard to beat; the project's edge is in the decision layer, not goal modeling.

**Decision:** The single source of truth for per-match (λ, μ) is **de-vigged live market odds, inverted per
match**. The penaltyblog history model is used **only** as a fallback for matches with no/illiquid market,
and for estimating the global ρ. One `match_model` package, `MatchProbabilityProvider` Protocol → `ScoreGrid`
with a `source` of `MARKET`/`HISTORY`.

**Consequences:** No need to prove an out-of-sample market-beating edge for the core system; eliminates the
blend ambiguity; simplest defensible pipeline. Forgoes any (unproven) alpha a trained model might add —
revisit only if WP7 shows it beats the market baseline on RPS.

**Alternatives:** Train-to-beat-market (high overfit risk on tiny samples); fixed blend (unjustified weights).
