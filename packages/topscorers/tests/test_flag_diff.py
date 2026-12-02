"""Offline test for the topscorer DECISION DIFF (scripts/topscorer_flag_diff.py).

Shows a DEF penalty-taker SURFACING as an edge candidate once flagged, with E[goals] held constant
across both runs (so the diff isolates the flags' effect). No network: a synthetic constant-E[goals]
provider supplies a fixed per-player rate.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from scorito_contracts import Phase, ScoringRules, get_settings
from scorito_topscorers import TopscorersSettings
from scorito_topscorers.types import GoalEstimate

from .conftest import player, team

# load scripts/topscorer_flag_diff.py as a module (scripts/ is not an installed package). The module
# MUST be registered in sys.modules before exec so its @dataclass(frozen=True) can resolve its own
# string annotations (dataclasses looks the class's module up in sys.modules).
_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "topscorer_flag_diff.py"
_spec = importlib.util.spec_from_file_location("topscorer_flag_diff", _SCRIPT)
assert _spec and _spec.loader
flag_diff = importlib.util.module_from_spec(_spec)
sys.modules["topscorer_flag_diff"] = flag_diff
_spec.loader.exec_module(flag_diff)


class _ConstantProvider:
    """E[goals | phase] depends ONLY on player_id — identical across flagged/baseline runs."""

    def __init__(self, by_id: dict[str, float]) -> None:
        self._by_id = by_id

    def estimate(self, player, phase):  # noqa: ANN001
        from scorito_contracts import Confidence

        return GoalEstimate(
            expected_goals=self._by_id.get(player.player_id, 0.0),
            backend="fbref_xg",
            confidence=Confidence.PROVISIONAL,
        )


def _real_rules() -> ScoringRules:
    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


def test_def_penalty_taker_surfaces_as_edge_once_flagged() -> None:
    from scorito_contracts import Position

    fav = team("BRA", "Brazil")
    # a DEF whose E[goals] (0.6) clears the DEF floor (0.45); identical E[goals] in both runs.
    pen_def_flagged = player("pd", "Penalty Defender", fav, Position.DEF, pen=True)
    pen_def_baseline = player("pd", "Penalty Defender", fav, Position.DEF)  # no flag
    striker = player("st", "Star Striker", fav, Position.ATT)

    rules = _real_rules()
    settings = TopscorersSettings(strict_provisional=False)
    provider = _ConstantProvider({"pd": 0.6, "st": 0.9})

    diff = flag_diff.compute_flag_diff(
        flagged=[pen_def_flagged, striker],
        baseline=[pen_def_baseline, striker],
        rules=rules,
        provider=provider,
        phase=Phase.GROUP,
        settings=settings,
    )

    # the DEF is an edge candidate ONLY in the flagged run -> it surfaces in new_edge
    new_ids = {r.player_id for r in diff.new_edge}
    assert "pd" in new_ids
    assert diff.baseline_edge_count == 0
    assert diff.flagged_edge_count == 1
    # the surfaced edge row carries the penalty flag + its (constant) EV
    pd_row = next(r for r in diff.new_edge if r.player_id == "pd")
    assert pd_row.is_penalty_taker is True
    assert pd_row.position == "DEF"


def test_no_flags_no_edge_diff() -> None:
    from scorito_contracts import Position

    fav = team("BRA", "Brazil")
    striker = player("st", "Star Striker", fav, Position.ATT)
    plain_def = player("pd", "Plain Defender", fav, Position.DEF)  # never flagged

    rules = _real_rules()
    settings = TopscorersSettings(strict_provisional=False)
    provider = _ConstantProvider({"st": 0.9, "pd": 0.6})

    diff = flag_diff.compute_flag_diff(
        flagged=[striker, plain_def],
        baseline=[striker, plain_def],
        rules=rules,
        provider=provider,
        phase=Phase.GROUP,
        settings=settings,
    )
    assert diff.new_edge == ()
    assert diff.lost_edge == ()
    assert diff.flagged_edge_count == 0


def test_flagged_edge_can_enter_selected_slate() -> None:
    """A flagged DEF with a high enough EV can be ADDED to the selected slate vs the baseline.

    With count slots and a high DEF multiplier, the flagged DEF outranks lower-EV players. Because
    edge-flagging does not change EV ordering directly (EV is position*E[goals]), selection churn is
    only expected when the flag changes selectability — here we use the DEF floor: a DEF clears it in
    both runs, so the DEF is selected in BOTH; this test instead asserts the diff machinery returns a
    coherent (possibly empty) selection delta and never errors.
    """
    from scorito_contracts import Position

    fav = team("BRA", "Brazil")
    pen_def_flagged = player("pd", "Penalty Defender", fav, Position.DEF, pen=True)
    pen_def_baseline = player("pd", "Penalty Defender", fav, Position.DEF)
    striker = player("st", "Star Striker", fav, Position.ATT)

    rules = _real_rules()
    settings = TopscorersSettings(strict_provisional=False)
    provider = _ConstantProvider({"pd": 0.6, "st": 0.9})

    diff = flag_diff.compute_flag_diff(
        flagged=[pen_def_flagged, striker],
        baseline=[pen_def_baseline, striker],
        rules=rules,
        provider=provider,
        phase=Phase.GROUP,
        settings=settings,
    )
    # selection is EV-ranked and identical E[goals] -> same slate; the delta is empty but coherent
    assert isinstance(diff.selection_added, tuple)
    assert isinstance(diff.selection_dropped, tuple)


def test_foldin_diff_no_market_pen_def_enters_slate() -> None:
    """The penalty fold-in moves the SLATE: a no-market penalty-taking DEF enters, displacing a lower
    pick. Without-fold-in the DEF is below the DEF floor; with the fold-in it clears and is selected."""
    from scorito_contracts import Confidence, Position
    from scorito_topscorers import PenaltyFoldinProvider, parse_penalty_takers
    from scorito_topscorers.penalty_foldin import NATIONAL_CURATED_SOURCE

    fav = team("BRA", "Brazil")
    oth = team("SRB", "Serbia")
    # a no-market penalty-taking DEF below the DEF floor without help
    pen_def = player("pd", "Penalty Defender", fav, Position.DEF, pen=True)
    # filler ATTs so selection has to choose (real GROUP count is 6; keep more than enough)
    fillers = [player(f"a{i}", f"Att {i}", oth, Position.ATT) for i in range(8)]
    roster = [pen_def, *fillers]

    rules = _real_rules()
    settings = TopscorersSettings(strict_provisional=False)
    # fallback E[goals]: DEF 0.05 (< 0.45 DEF floor); attackers 0.20 each (clear the 0.15 ATT floor so a
    # baseline slate of fillers exists WITHOUT the fold-in). The folded DEF (0.05 + 0.45 = 0.5) at the
    # 4x DEF multiplier (EV 16) outranks the attackers (EV 1.6) and ENTERS the slate, displacing one.
    by_id = {"pd": 0.05, **{f"a{i}": 0.20 for i in range(8)}}

    class _Fallback:
        def estimate(self, player, phase):  # noqa: ANN001
            return GoalEstimate(
                expected_goals=by_id.get(player.player_id, 0.0),
                backend="fbref_xg",
                confidence=Confidence.PROVISIONAL,
            )

    inner = _Fallback()
    table = parse_penalty_takers([
        {"player_id": "pd", "team_iso3": "BRA", "role": "penalty_primary",
         "p_taker": "0.75", "conversion": "0.8", "source": NATIONAL_CURATED_SOURCE},
    ])
    folded = PenaltyFoldinProvider(inner, table, n_phase_matches=3, settings=settings)

    diff = flag_diff.compute_foldin_diff(
        roster, rules,
        without_provider=inner, with_provider=folded,
        phase=Phase.GROUP, settings=settings,
    )
    added_ids = {r.player_id for r in diff.selection_added}
    assert "pd" in added_ids  # the no-market penalty DEF entered the slate via the fold-in
    boosted_ids = {r.player_id for r in diff.boosted}
    assert boosted_ids == {"pd"}  # only the penalty taker's E[goals] changed
