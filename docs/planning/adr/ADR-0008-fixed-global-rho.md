# ADR-0008 — Fixed global Dixon-Coles ρ (don't free it per match)

**Status:** Proposed

**Context:** De-vigged 1X2 + O/U 2.5 gives only 3 independent constraints — enough to identify (λ, μ) plus
one shape parameter. Freeing ρ per match is under-determined and overfits (noisy, unstable ρ).

**Decision:** Estimate a single global ρ once (≈ −0.13) from a penaltyblog `DixonColesGoalModel` fit on
martj42 history (`get_params()`), then hold it fixed; per match, solve only (λ, μ) via the supremacy=λ−μ /
total=λ+μ reparametrization.

**Consequences:** Stable, well-posed inversion; the low-score (draw) correction is captured without
over-parameterizing. ρ is a mild approximation across teams/eras — acceptable; revisit only if calibration
fails.

**Alternatives:** Free ρ per match (under-identified); ρ=0 / pure Poisson (understates draws); full
bivariate-Poisson λ₃ per match (same identifiability problem).
