"""The offline demo runs end to end on the synthetic fixture."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parents[3] / "scripts" / "demo.py"


def _load_demo():
    spec = importlib.util.spec_from_file_location("scorito_demo", DEMO)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_demo_produces_finite_picks():
    demo = _load_demo()
    result = demo.run_demo()
    assert len(result.picks) == 6
    assert all(math.isfinite(p.expected_points) and p.expected_points > 0 for p in result.picks)
    assert len(result.topscorers) == 6
    assert math.isfinite(result.total_expected_points)
    assert "Expected points:" in demo.render(result)
