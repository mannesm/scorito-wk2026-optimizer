# ADR-0004 — Multiplicative de-vig only

**Status:** Proposed

**Context:** Three de-vig methods exist (multiplicative, power, Shin). Betting blogs claim power dominates,
but penaltyblog's own empirical test found multiplicative most accurate (RPS 0.19724) with negligible
differences. Method choice adds a tuning knob with no demonstrated value at WC sample sizes.

**Decision:** Use **multiplicative** normalization (via `pb.implied`) for de-vigging 1X2 + O/U. No
power/Shin tuning.

**Consequences:** One fewer hyperparameter to overfit; simplest. If a later backtest shows another method
wins on out-of-sample RPS, swap it (it's a one-line change behind the de-vig function).

**Alternatives:** Power/Shin (favourite-longshot/insider modeling — unjustified complexity here); backtest-
selected method (deferred; not worth pre-deadline).
