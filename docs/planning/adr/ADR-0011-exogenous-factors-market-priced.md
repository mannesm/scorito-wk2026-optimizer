# ADR-0011 — Exogenous factors (weather, heat, altitude, travel, kickoff time) are market-priced; not modeled in the core

**Status:** Proposed

**Context:** WC2026 venues vary wildly — extreme summer heat/humidity in Sun Belt/Mexican cities, **altitude
in Mexico City (~2 240 m) and Guadalajara (~1 560 m)**, roofed/air-conditioned stadia (Dallas, Houston,
Atlanta, LA, Vancouver), long travel, and midday vs evening kickoffs. These genuinely affect tempo, total
goals (heat ↓ goals; altitude historically ↑ goals/longer shots), and stamina for non-acclimatized teams.
The question: model them as features?

**Decision:** **Do NOT model exogenous conditions explicitly in the market-anchored core.** The betting
market already prices venue, weather, altitude, kickoff time, and travel into the de-vigged 1X2 + O/U that we
invert to (λ, μ) — modeling them again is double-counting and an implicit "beat-the-market" claim we have
rejected ([ADR-0003](ADR-0003-market-anchored-primary.md)). Two cheap, bounded exceptions:
1. **Sanity-panel flag only** (qualitative): tag matches at altitude or extreme-heat midday kickoffs as
   "higher totals uncertainty" so a human can eyeball them — no quantitative adjustment, no false precision.
2. **History-fallback path (marketless matches) MAY** add a coarse altitude/heat adjustment **iff** WP7
   backtest shows it beats the market baseline on RPS (it likely won't on the few marketless matches).

**Consequences:** Avoids an over-optimization with thin signal and no data in the free stack (martj42 has
city/country but no temperature/humidity/kickoff conditions; a weather API + a fitted heat→goals interaction
is a research project competing with the market). Keeps the model simple and honest. Altitude (Mexico City)
is the one semi-systematic effect — captured by the market and surfaced via the sanity flag.

**Alternatives:** Build a weather/altitude feature (high effort, thin/ noisy signal, needs a paid weather
feed + validated interaction, double-counts the market); ignore entirely with no flag (loses a cheap human
sanity cue for the handful of extreme venues).
