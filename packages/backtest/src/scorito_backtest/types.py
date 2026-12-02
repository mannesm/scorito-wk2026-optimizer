"""WP7-local contracts (PROVISIONAL — WP7 §3, to be confirmed with the WP0 owner).

These live here (not in ``scorito_contracts``) to avoid bloating the shared contracts package; if WP8
later needs to type the CLI output without importing ``backtest`` they can be promoted. They subclass
nothing from contracts beyond pydantic — ``CalibrationReport`` / ``RuleScoringResult`` themselves
already live in ``scorito_contracts``.

``contract_gap`` (returned to the architect): these three types are not yet in WP0. They are additive
and used only by WP7 + (eventually) WP8's CLI rendering.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict
from scorito_contracts import CalibrationReport, RuleScoringResult


class WalkForwardFold(BaseModel):
    """One point-in-time fold: train strictly before ``test_date`` (leakage tripwire persisted)."""

    model_config = ConfigDict(frozen=True)

    test_date: date
    n_train: int
    n_test: int
    train_max_date: date | None  # asserted < test_date; None when the train set is empty


class ThresholdCheck(BaseModel):
    """One gate check: observed vs threshold + pass/fail + whether it is blocking."""

    model_config = ConfigDict(frozen=True)

    name: str  # "rps_max" | "calibration_ece_max" | "beats_market" | "leakage_free"
    observed: float | bool | None
    threshold: float | bool | None
    passed: bool
    blocking: bool = True
    detail: str = ""


class BacktestVerdict(BaseModel):
    """The deterministic gate result: pass/fail (AND over BLOCKING checks) + the full breakdown.

    ``passed`` is the AND over *blocking* checks only — a failed informational check (e.g.
    ``beats_market`` when non-blocking) is recorded but does not fail the build (WP7 §4/§7).
    """

    model_config = ConfigDict(frozen=True)

    passed: bool
    checks: tuple[ThresholdCheck, ...]
    reports: tuple[CalibrationReport, ...] = ()
    rule_scoring: tuple[RuleScoringResult, ...] = ()
    reliability_diagram_paths: tuple[str, ...] = ()
    folds: tuple[WalkForwardFold, ...] = ()
    fixtures_digest: str = ""  # determinism proof: identical inputs -> identical digest
    generated_utc: datetime | None = None  # stamp; EXCLUDED from the digest

    @property
    def blocking_failures(self) -> tuple[ThresholdCheck, ...]:
        return tuple(c for c in self.checks if c.blocking and not c.passed)
