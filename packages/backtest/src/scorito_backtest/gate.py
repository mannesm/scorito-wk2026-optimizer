"""The deterministic backtest GATE — what ``scorito backtest --gate`` and the overnight Stop hook call.

``backtest_gate(...) -> BacktestVerdict`` AND-s a set of threshold checks. The verdict's ``passed`` is
the AND over BLOCKING checks only (a failed informational check is recorded, not fatal — WP7 §4/§7).

Checks:
  * ``leakage_free``        — BLOCKING, always True (any leakage raises ``TemporalLeakageError`` long
                              before this point; this check records that the walk-forward completed
                              with every fold's ``train_max_date < test_date``).
  * ``rps_max``             — BLOCKING. Per-dataset RPS ≤ ``rps_max``. PROVISIONAL ceiling.
  * ``calibration_ece_max`` — BLOCKING. Per-dataset mean ECE ≤ ``calibration_ece_max``.
  * ``beats_market``        — informational/non-blocking by default (the market-anchored core IS the
                              market; the history fallback is not expected to beat it — R2). Recorded
                              only when ``vs_market_rps`` is present.

Determinism: same reports + same thresholds -> same verdict (no wall-clock except ``generated_utc``,
which is excluded from ``fixtures_digest``).
"""

from __future__ import annotations

from collections.abc import Sequence

import structlog
from scorito_contracts import CalibrationReport

from .config import BacktestSettings, get_backtest_settings
from .types import BacktestVerdict, ThresholdCheck, WalkForwardFold

log = structlog.get_logger(__name__)


def _ece_of(report: CalibrationReport, *, min_per_bin: int) -> float:
    """Mean ECE over the report's flattened reliability bins (predicted, observed, n)."""
    kept = [(p, o, n) for (p, o, n) in report.reliability_bins if n >= min_per_bin]
    total = sum(n for (_p, _o, n) in kept)
    if total == 0:
        return 0.0
    return float(sum(n * abs(o - p) for (p, o, n) in kept) / total)


def build_checks(
    reports: Sequence[CalibrationReport],
    folds: Sequence[WalkForwardFold],
    *,
    settings: BacktestSettings,
) -> list[ThresholdCheck]:
    """The full ordered check list for the supplied per-dataset reports + folds."""
    checks: list[ThresholdCheck] = []

    # leakage_free (BLOCKING, always). Reaching here means every fold passed the splitter assertion.
    leak_ok = all(
        (f.train_max_date is None) or (f.train_max_date < f.test_date) for f in folds
    )
    checks.append(
        ThresholdCheck(
            name="leakage_free",
            observed=leak_ok,
            threshold=True,
            passed=leak_ok,
            blocking=True,
            detail=f"{len(folds)} folds; all train_max_date < test_date" if leak_ok else "LEAK",
        )
    )

    for report in reports:
        checks.append(
            ThresholdCheck(
                name="rps_max",
                observed=report.rps,
                threshold=settings.rps_max,
                passed=report.rps <= settings.rps_max,
                blocking=True,
                detail=f"{report.dataset}: RPS={report.rps:.4f} (n={report.n_matches})",
            )
        )
        ece = _ece_of(report, min_per_bin=settings.reliability_min_per_bin)
        checks.append(
            ThresholdCheck(
                name="calibration_ece_max",
                observed=ece,
                threshold=settings.calibration_ece_max,
                passed=ece <= settings.calibration_ece_max,
                blocking=True,
                detail=f"{report.dataset}: ECE={ece:.4f}",
            )
        )
        if report.vs_market_rps is not None:
            if report.rps_market_subset is None:
                # FOOTGUN GUARD: a market RPS WITHOUT its paired model-subset RPS would force an unfair
                # all-match-vs-subset comparison. That should be impossible (evaluate() always sets both
                # together), so we SKIP the beats_market check with a loud warning rather than silently
                # comparing the wrong numbers. No silent failures (CLAUDE.md).
                log.warning(
                    "backtest.beats_market.skipped_unpaired",
                    dataset=report.dataset,
                    reason="vs_market_rps present but rps_market_subset is None (cannot pair fairly)",
                )
            else:
                # FAIR PAIRED comparison: model RPS and market RPS BOTH over the same covered subset.
                model_subset = report.rps_market_subset
                delta = model_subset - report.vs_market_rps  # model − market (<=0 = model beats)
                checks.append(
                    ThresholdCheck(
                        name="beats_market",
                        observed=delta,
                        threshold=0.0,
                        passed=delta <= 0.0,
                        blocking=settings.beats_market_blocking,
                        detail=(
                            f"{report.dataset}: model RPS={model_subset:.4f} vs market "
                            f"{report.vs_market_rps:.4f} (Δ={delta:+.4f}, paired over the covered "
                            "subset)"
                        ),
                    )
                )
    return checks


def backtest_gate(
    reports: Sequence[CalibrationReport],
    folds: Sequence[WalkForwardFold] = (),
    *,
    settings: BacktestSettings | None = None,
    rule_scoring: Sequence = (),
    reliability_diagram_paths: Sequence[str] = (),
    fixtures_digest: str = "",
    generated_utc=None,
) -> BacktestVerdict:
    """Assemble the deterministic :class:`BacktestVerdict` from reports + folds.

    ``passed`` = AND over BLOCKING checks. Pure: no IO, no wall-clock except the optional
    ``generated_utc`` stamp (caller-supplied so the function stays deterministic/testable).
    """
    settings = settings or get_backtest_settings()
    checks = build_checks(reports, folds, settings=settings)
    passed = all(c.passed for c in checks if c.blocking)
    verdict = BacktestVerdict(
        passed=passed,
        checks=tuple(checks),
        reports=tuple(reports),
        rule_scoring=tuple(rule_scoring),
        reliability_diagram_paths=tuple(reliability_diagram_paths),
        folds=tuple(folds),
        fixtures_digest=fixtures_digest,
        generated_utc=generated_utc,
    )
    log.info(
        "backtest.gate",
        passed=passed,
        n_checks=len(checks),
        blocking_failures=[c.name for c in verdict.blocking_failures],
    )
    return verdict


# Re-exported for callers that want the contract-bins ECE directly.
ece_of_bins = _ece_of
