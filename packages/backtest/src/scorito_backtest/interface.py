"""Public Protocols for WP7 (house layout). ``service.py`` implements them.

Downstream (WP8 orchestration) registers the CLI command, but the gate function lives in ``gate.py``
so it is unit-testable, and these Protocols type the consumer surface.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from scorito_contracts import CalibrationReport, Entry, RuleScoringResult

from .rule_scoring import RealizedResults
from .types import BacktestVerdict
from .walkforward import MatchRecord, Predictor


@runtime_checkable
class Backtester(Protocol):
    """Runs the point-in-time walk-forward and returns a per-dataset CalibrationReport."""

    def run_calibration(
        self, dataset: str, records: Sequence[MatchRecord], predictor: Predictor
    ) -> CalibrationReport: ...


@runtime_checkable
class RuleScorer(Protocol):
    """Scores a fully-built Entry against the ACTUAL Scorito rules on a past event."""

    def score_entry(self, entry: Entry, results: RealizedResults) -> RuleScoringResult: ...


@runtime_checkable
class Gate(Protocol):
    """The deterministic pass/fail gate the overnight Stop hook consumes."""

    def gate(self) -> BacktestVerdict: ...
