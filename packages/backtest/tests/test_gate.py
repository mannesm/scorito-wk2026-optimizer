"""Gate + service tests: good synthetic model passes, a deliberately-bad (random) model fails,
determinism (identical verdict/digest), leakage_free check, vs-market informational, N=1 disclaimer."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from scorito_backtest import gate as gate_mod
from scorito_backtest.config import BacktestSettings
from scorito_backtest.service import N1_DISCLAIMER, BacktestService, Dataset
from scorito_backtest.walkforward import MatchRecord, grids_predictor

from .conftest import grid_from_matrix, make_record, poisson_grid


def _strong_favorite_records(n: int = 40, seed: int = 1) -> list[MatchRecord]:
    """A clean synthetic tournament where strong home favorites win ~as predicted (low RPS)."""
    rng = np.random.default_rng(seed)
    recs: list[MatchRecord] = []
    start = date(2022, 1, 1)
    for i in range(n):
        # heavy home favorite: P(home) ~0.7
        r = rng.random()
        hg, ag = (2, 0) if r < 0.7 else ((1, 1) if r < 0.85 else (0, 1))
        d = date.fromordinal(start.toordinal() + i)  # one match per day -> every fold has train
        recs.append(make_record(f"m{i}", "AAA", "BBB", d, hg, ag, neutral=True))
    return recs


def _calibrated_grids(recs: list[MatchRecord]):
    # A well-calibrated predictor for the favorite world: P(home)~0.7. Poisson lam_home>lam_away.
    return [poisson_grid(r.match.match_id, 1.6, 0.55) for r in recs]


def _bad_grids(recs: list[MatchRecord]):
    # A deliberately BAD model: most mass on AWAY even though HOME usually wins -> badly
    # miscalibrated, high RPS. Deterministic (no RNG needed).
    grids = []
    for r in recs:
        m = np.array([[0.02, 0.02, 0.30], [0.02, 0.02, 0.30], [0.02, 0.02, 0.28]])
        m = m / m.sum()
        grids.append(grid_from_matrix(r.match.match_id, m.tolist()))
    return grids


def test_gate_passes_on_good_model():
    recs = _strong_favorite_records()
    ds = Dataset(name="GOOD", records=recs, predictor=grids_predictor(_calibrated_grids(recs)))
    svc = BacktestService(BacktestSettings(rps_max=0.25, calibration_ece_max=0.25))
    verdict = svc.gate([ds], stamp=False)
    assert verdict.passed is True
    assert any(c.name == "leakage_free" and c.passed for c in verdict.checks)
    rps_check = [c for c in verdict.checks if c.name == "rps_max"][0]
    assert isinstance(rps_check.observed, float)
    assert rps_check.observed <= 0.25


def test_gate_fails_on_bad_model():
    recs = _strong_favorite_records()
    ds = Dataset(name="BAD", records=recs, predictor=grids_predictor(_bad_grids(recs)))
    svc = BacktestService(BacktestSettings(rps_max=0.25, calibration_ece_max=0.10))
    verdict = svc.gate([ds], stamp=False)
    assert verdict.passed is False
    assert verdict.blocking_failures  # at least one blocking check failed


def test_gate_tiny_rps_max_blocks_loop():
    # Acceptance #4: a deliberately tiny rps_max -> fail (proves the Stop hook can be blocked).
    recs = _strong_favorite_records()
    ds = Dataset(name="GOOD", records=recs, predictor=grids_predictor(_calibrated_grids(recs)))
    svc = BacktestService(BacktestSettings(rps_max=0.0001))
    verdict = svc.gate([ds], stamp=False)
    assert verdict.passed is False


def test_gate_deterministic_same_digest_and_checks():
    recs = _strong_favorite_records()
    ds = Dataset(name="GOOD", records=recs, predictor=grids_predictor(_calibrated_grids(recs)))
    svc = BacktestService(BacktestSettings(rps_max=0.25, calibration_ece_max=0.25))
    v1 = svc.gate([ds], stamp=False)
    v2 = svc.gate([ds], stamp=False)
    assert v1.fixtures_digest == v2.fixtures_digest
    assert v1.passed == v2.passed
    assert v1.checks == v2.checks  # frozen pydantic models compare by value
    assert v1 == v2  # generated_utc is None for both (stamp=False)


def test_gate_digest_changes_with_inputs():
    recs = _strong_favorite_records()
    svc = BacktestService(BacktestSettings(rps_max=0.25, calibration_ece_max=0.25))
    ds1 = Dataset(name="GOOD", records=recs, predictor=grids_predictor(_calibrated_grids(recs)))
    recs2 = [replace(recs[0], home_score=5, away_score=5), *recs[1:]]
    ds2 = Dataset(name="GOOD", records=recs2, predictor=grids_predictor(_calibrated_grids(recs2)))
    assert svc.gate([ds1], stamp=False).fixtures_digest != svc.gate([ds2], stamp=False).fixtures_digest


def test_leakage_free_check_present_and_blocking():
    recs = _strong_favorite_records()
    ds = Dataset(name="GOOD", records=recs, predictor=grids_predictor(_calibrated_grids(recs)))
    verdict = BacktestService(BacktestSettings()).gate([ds], stamp=False)
    leak = [c for c in verdict.checks if c.name == "leakage_free"][0]
    assert leak.blocking is True
    assert leak.passed is True


def test_vs_market_check_is_informational_by_default():
    recs = _strong_favorite_records(n=20)
    market = {r.match.match_id: (0.999, 0.0005, 0.0005) for r in recs}  # absurdly perfect "market"
    ds = Dataset(
        name="MKT",
        records=recs,
        predictor=grids_predictor(_calibrated_grids(recs)),
        market_probs=market,
    )
    svc = BacktestService(BacktestSettings(rps_max=0.25, calibration_ece_max=0.25))
    verdict = svc.gate([ds], stamp=False)
    beats = [c for c in verdict.checks if c.name == "beats_market"]
    assert beats and beats[0].blocking is False  # informational -> does not fail the build
    assert verdict.passed is True  # model still passes despite "losing" to the fake market


def test_empty_datasets_raises():
    from scorito_backtest.errors import EmptyDatasetError

    with pytest.raises(EmptyDatasetError):
        BacktestService().gate([])


def test_diagram_rendered_to_disk(tmp_path):
    recs = _strong_favorite_records(n=20)
    ds = Dataset(name="GOOD", records=recs, predictor=grids_predictor(_calibrated_grids(recs)))
    svc = BacktestService(BacktestSettings())
    verdict = svc.gate([ds], diagram_dir=tmp_path, stamp=False)
    assert verdict.reliability_diagram_paths
    svg = tmp_path / "reliability_GOOD.svg"
    assert svg.exists()
    assert "<svg" in svg.read_text()


def test_n1_disclaimer_nonempty_and_warns():
    assert N1_DISCLAIMER
    assert "N=1" in N1_DISCLAIMER
    assert "NOT validated" in N1_DISCLAIMER


def test_gate_helper_pure_function():
    # gate.backtest_gate is pure: same reports+folds -> identical verdict.
    from scorito_backtest.types import WalkForwardFold
    from scorito_contracts import CalibrationReport

    report = CalibrationReport(
        dataset="X",
        n_matches=10,
        rps=0.18,
        reliability_bins=((0.5, 0.5, 10),),
    )
    folds = (
        WalkForwardFold(
            test_date=date(2022, 1, 2), n_train=5, n_test=5, train_max_date=date(2022, 1, 1)
        ),
    )
    v1 = gate_mod.backtest_gate([report], folds, settings=BacktestSettings())
    v2 = gate_mod.backtest_gate([report], folds, settings=BacktestSettings())
    assert v1 == v2 and v1.passed is True
