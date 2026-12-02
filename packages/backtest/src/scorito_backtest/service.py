"""BacktestService — the concrete WP7 orchestrator (offline, deterministic).

Exposes:
  * ``run_calibration(dataset, records, predictor, ...)`` -> CalibrationReport + folds, optionally
    rendering the required reliability diagram.
  * ``score_entry(entry, results, ...)`` -> RuleScoringResult (the rule-scoring leg; N=1 disclaimer is
    the CLI's responsibility — WP8 — but :data:`N1_DISCLAIMER` is exported here as the single source).
  * ``gate(datasets)`` -> BacktestVerdict — the deterministic pass/fail the overnight Stop hook calls.

No network, no penaltyblog import: the predictor is injected (fixture grids for the fast path; the WP2
history model for the slow path). ``fixtures_digest`` proves determinism over the inputs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import structlog
from scorito_contracts import CalibrationReport, Entry, RuleScoringResult

from . import gate as _gate
from . import rule_scoring, walkforward
from .config import BacktestSettings, get_backtest_settings
from .errors import EmptyDatasetError
from .reliability_diagram import render_reliability_svg
from .rule_scoring import RealizedResults
from .types import BacktestVerdict, WalkForwardFold
from .walkforward import MatchRecord, Predictor

log = structlog.get_logger(__name__)

# The single source of the N=1 over-claim disclaimer (R6, LOCKED). The CLI (WP8) prints this above
# any RuleScoringResult; tests assert it is reachable + non-empty.
N1_DISCLAIMER = (
    "DISCLAIMER (R6): rule-scoring measures realized Scorito points on ONE past tournament. "
    "With 2-3 tournaments N=1 for any tournament-level claim — the pool-RANK / P(win) strategy is "
    "NOT validated here. Only per-match RPS + score-grid calibration are validated."
)


@dataclass(frozen=True)
class Dataset:
    """A self-contained backtest dataset: realized match records + the predictor under test.

    ``records`` are the realized matches (with dates) for the walk-forward; ``predictor`` maps a test
    match + its strictly-prior training records to a 1X2 vector (use ``walkforward.grids_predictor``
    for the fixture path). ``market_probs`` (optional) are de-vigged pre-kickoff odds for the baseline.
    """

    name: str
    records: Sequence[MatchRecord]
    predictor: Predictor
    market_probs: Mapping[str, tuple[float, float, float]] | None = None


class BacktestService:
    """Concrete :class:`~scorito_backtest.interface.Backtester` / ``RuleScorer`` / ``Gate``."""

    def __init__(self, settings: BacktestSettings | None = None) -> None:
        self.settings = settings or get_backtest_settings()

    # ---- calibration (walk-forward) -----------------------------------------

    def run_calibration(
        self,
        dataset: str,
        records: Sequence[MatchRecord],
        predictor: Predictor,
        *,
        market_probs: Mapping[str, tuple[float, float, float]] | None = None,
        diagram_dir: str | Path | None = None,
    ) -> tuple[CalibrationReport, list[WalkForwardFold], str | None]:
        """Run the point-in-time walk-forward; optionally render the reliability diagram.

        Returns ``(report, folds, diagram_path|None)``. Raises ``EmptyDatasetError`` (no silent pass)
        when nothing is scorable. The temporal-leakage assertion fires inside ``walkforward.folds``.
        """
        report, folds = walkforward.evaluate(
            records,
            predictor,
            dataset=dataset,
            train_window_days=self.settings.train_window_days,
            n_bins=self.settings.reliability_bins,
            min_per_bin=self.settings.reliability_min_per_bin,
            market_probs=dict(market_probs) if market_probs else None,
        )
        diagram_path: str | None = None
        if diagram_dir is not None:
            diagram_path = render_reliability_svg(
                report.reliability_bins,
                Path(diagram_dir) / f"reliability_{dataset}.svg",
                title=f"Reliability — {dataset} (RPS={report.rps:.3f}, n={report.n_matches})",
            )
        return report, folds, diagram_path

    # ---- rule scoring (the EV-machinery leg) --------------------------------

    def score_entry(
        self,
        entry: Entry,
        results: RealizedResults,
        *,
        group_orientation: Mapping[str, Mapping[str, tuple[str, str]]] | None = None,
    ) -> RuleScoringResult:
        """Score ``entry`` against the actual rules on a past tournament (machinery validation only).

        Loads the rules from the verified ``config/scoring_rules.yaml`` via the contracts settings.
        N=1 disclaimer (:data:`N1_DISCLAIMER`) is the CLI's job to print.
        """
        rules = self._load_rules()
        return rule_scoring.score_entry(
            entry, results, rules, group_orientation=group_orientation
        )

    # ---- the gate ------------------------------------------------------------

    def gate(
        self,
        datasets: Sequence[Dataset],
        *,
        diagram_dir: str | Path | None = None,
        rule_scoring_results: Sequence[RuleScoringResult] = (),
        stamp: bool = True,
    ) -> BacktestVerdict:
        """Run every dataset's walk-forward + assemble the deterministic verdict.

        ``passed`` is the AND over BLOCKING checks across all datasets. ``fixtures_digest`` hashes the
        inputs (dataset names, record dates/scores, market coverage) so identical inputs -> identical
        digest (acceptance #4). ``generated_utc`` is stamped (excluded from the digest) only when
        ``stamp`` is True; tests pass ``stamp=False`` for byte-identical verdicts.
        """
        if not datasets:
            raise EmptyDatasetError("gate() received no datasets.")

        reports: list[CalibrationReport] = []
        all_folds: list[WalkForwardFold] = []
        diagram_paths: list[str] = []

        for ds in datasets:
            report, folds, diagram = self.run_calibration(
                ds.name,
                ds.records,
                ds.predictor,
                market_probs=ds.market_probs,
                diagram_dir=diagram_dir,
            )
            reports.append(report)
            all_folds.extend(folds)
            if diagram is not None:
                diagram_paths.append(diagram)

        digest = self._fixtures_digest(datasets)
        generated = datetime.now(UTC) if stamp else None
        verdict = _gate.backtest_gate(
            reports,
            all_folds,
            settings=self.settings,
            rule_scoring=rule_scoring_results,
            reliability_diagram_paths=diagram_paths,
            fixtures_digest=digest,
            generated_utc=generated,
        )
        return verdict

    # ---- the runnable default gate (what the CLI / Stop hook calls) ----------

    def run_default_gate(
        self,
        datasets: tuple[str, ...] = ("WC2022",),
        *,
        diagram_dir: str | Path | None = None,
    ) -> BacktestVerdict:
        """Load real past-tournament records from martj42 + a point-in-time WP2 history predictor,
        then run :meth:`gate` over them.

        This is the production entry point for ``scorito backtest --gate`` and the overnight Stop hook.
        It fits the Dixon-Coles history model STRICTLY per matchday (no leakage) and runs offline apart
        from the one-time martj42 fetch (cached thereafter). Past odds are NOT fetched (paid — WP7 §4),
        so ``vs_market_rps`` is None for these datasets. ``scorito_data`` / ``scorito_match_model`` are
        imported lazily inside :mod:`scorito_backtest.datasets` so the fast unit suite never needs them.

        Default dataset is WC2022 only (a full, neutral-venue tournament) to keep the walk-forward
        bounded (~2-3 min for the per-matchday penaltyblog fits).
        """
        from .datasets import build_datasets

        built = build_datasets(datasets, xi=self.settings.xi)
        log.info("backtest.run_default_gate", datasets=list(datasets))
        return self.gate(built, diagram_dir=diagram_dir)

    # ---- helpers -------------------------------------------------------------

    def _load_rules(self):
        from scorito_contracts import ScoringRules, get_settings

        return ScoringRules.from_yaml(get_settings().scoring_rules_path)

    @staticmethod
    def _fixtures_digest(datasets: Sequence[Dataset]) -> str:
        """A stable hash of the dataset inputs (determinism proof, excludes wall-clock)."""
        payload = []
        for ds in sorted(datasets, key=lambda d: d.name):
            rows = sorted(
                (
                    r.match.match_id,
                    r.match_date.isoformat(),
                    r.home_score,
                    r.away_score,
                    r.neutral,
                )
                for r in ds.records
            )
            market = sorted((ds.market_probs or {}).keys())
            payload.append({"name": ds.name, "rows": rows, "market": market})
        blob = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]
