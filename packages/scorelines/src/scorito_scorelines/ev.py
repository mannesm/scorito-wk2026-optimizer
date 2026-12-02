"""The EV kernel: true E[Scorito points] per candidate scoreline, and the per-match argmax.

CENTRAL CORRECTNESS FACT (research §4, Gneiting 2011 / Heinrich 2014): the *modal* scoreline is
non-elicitable and is generally NOT the EV-maximizing pick. We therefore compute, for every candidate
pick ``(h, a)``, the full expectation

    E[points | pick] = sum over all grid cells (i, j) of P(i, j) * points_for_match(phase, h, a, i, j)

and ``argmax`` over that surface — never ``argmax matrix[i][j]`` (the mode). ``points_for_match`` is
the rule-agnostic kernel on ``ScoringRules`` (it already honors the verified non-stacking
``max(exact, toto)`` semantics, plus the optional closeness / goal-difference flags), so flipping a
scoring constant in ``config/scoring_rules.yaml`` recomputes with no code change (R1 / ADR-0005).
"""

from __future__ import annotations

from collections.abc import Sequence

import structlog
from scorito_contracts import Phase, ScoreGrid, ScoringRules

from .config import ScorelinesSettings, get_scorelines_settings
from .errors import DegenerateGridError

log = structlog.get_logger(__name__)

# The set of dotted rule paths the EV kernel reads, for the provisional gate (assert_verified).
# closeness_tier / goal_difference_bonus / stacking are only "used" when present + non-trivial; the
# stacking flag is always read (it controls the formula), so it is always in the base set.
EV_BASE_RULE_PATHS: frozenset[str] = frozenset(
    {"stacking.exact_and_toto_stack"}
)


def used_rule_paths(phase: Phase, rules: ScoringRules) -> set[str]:
    """Dotted KNOWN_RULE_PATHS the EV kernel depends on for ``phase`` (for ``assert_verified``).

    Always includes the per-phase exact/toto and the stacking flag. ``closeness_tier`` /
    ``goal_difference_bonus`` are not in KNOWN_RULE_PATHS (they are global, optional, currently null
    and verified at the YAML level), so they are intentionally NOT asserted here — a confirmed-minimal
    ruleset must not be blocked by unused disputed fields (WP3 §4.C).
    """
    used = set(EV_BASE_RULE_PATHS)
    used.add(f"match.{phase.value}.exact")
    used.add(f"match.{phase.value}.toto")
    return used


def validate_grid(grid: ScoreGrid, *, tol: float = 1e-6) -> None:
    """Defense-in-depth: a grid must be a non-empty square-ish matrix summing to ~1, all >= 0.

    WP2 normalizes, but we never silently trust a degenerate grid (no silent failures).
    """
    matrix = grid.matrix
    if not matrix or not matrix[0]:
        raise DegenerateGridError(f"Grid {grid.match_id!r} is empty.")
    total = 0.0
    for i, row in enumerate(matrix):
        if not row:
            raise DegenerateGridError(f"Grid {grid.match_id!r} row {i} is empty.")
        for p in row:
            if p < 0.0:
                raise DegenerateGridError(
                    f"Grid {grid.match_id!r} has negative probability mass ({p})."
                )
            total += p
    if abs(total - 1.0) > tol:
        raise DegenerateGridError(
            f"Grid {grid.match_id!r} sums to {total!r} (expected 1.0 +/- {tol})."
        )


def _candidate_picks(grid: ScoreGrid, clamp: int | None) -> list[tuple[int, int]]:
    """Candidate (home, away) picks. Clamp bounds the *pick* search; EV still sums the full grid."""
    n_home = len(grid.matrix)
    n_away = max(len(row) for row in grid.matrix)
    hi_home = n_home if clamp is None else min(clamp + 1, n_home)
    hi_away = n_away if clamp is None else min(clamp + 1, n_away)
    return [(h, a) for h in range(hi_home) for a in range(hi_away)]


def expected_points_for_pick(
    pick: tuple[int, int], grid: ScoreGrid, phase: Phase, rules: ScoringRules
) -> float:
    """E[points] for one pick = sum_{i,j} P(i, j) * points_for_match(phase, h, a, i, j).

    Sums over the FULL grid support (not the clamped candidate window).
    """
    h, a = pick
    ev = 0.0
    for i, row in enumerate(grid.matrix):
        for j, p in enumerate(row):
            if p == 0.0:
                continue
            ev += p * rules.points_for_match(phase, h, a, i, j)
    return ev


def expected_points(
    grid: ScoreGrid,
    phase: Phase,
    rules: ScoringRules,
    *,
    settings: ScorelinesSettings | None = None,
) -> dict[tuple[int, int], float]:
    """Full per-candidate EV surface: ``{(home, away): E[points]}``.

    The basis for ``top_alternatives`` and for WP6 contrarian re-ranking. Validates the grid first.
    """
    settings = settings or get_scorelines_settings()
    validate_grid(grid, tol=settings.grid_sum_tol)
    candidates = _candidate_picks(grid, settings.candidate_clamp_max_goals)
    return {
        pick: expected_points_for_pick(pick, grid, phase, rules) for pick in candidates
    }


# EVs equal up to this tolerance are treated as a tie, so float accumulation-order noise (last-ULP
# differences from summing the grid in different orders) does NOT defeat the deterministic tie-break.
EV_TIE_TOL: float = 1e-9


def _tiebreak_rank(item: tuple[tuple[int, int], float]) -> tuple[float, int, int]:
    """Sort key: higher EV first, then DETERMINISTIC tie-break = fewer total goals, then home-favored.

    Returns a key for ``sorted(..., reverse=True)``. The EV is quantized to ``EV_TIE_TOL`` so that
    mathematically-equal picks that differ only by float noise sort purely by the deterministic
    secondary keys. Negating the secondary keys means that under reverse sort: lower total goals wins,
    and (for equal totals) higher home-minus-away wins.
    """
    (h, a), ev = item
    quantized = round(ev / EV_TIE_TOL) if EV_TIE_TOL > 0 else ev
    return (quantized, -(h + a), (h - a))


def rank_surface(
    surface: dict[tuple[int, int], float],
) -> list[tuple[int, int, float]]:
    """Return ``[(home, away, ev), ...]`` sorted by EV desc with the deterministic tie-break."""
    ordered = sorted(surface.items(), key=_tiebreak_rank, reverse=True)
    return [(h, a, ev) for (h, a), ev in ordered]


def argmax_scoreline(
    grid: ScoreGrid,
    phase: Phase,
    rules: ScoringRules,
    *,
    settings: ScorelinesSettings | None = None,
    top_k: int | None = None,
) -> tuple[int, int, float, tuple[tuple[int, int, float], ...]]:
    """The EV-maximizing pick + the next-best alternatives (for the sanity panel).

    Returns ``(home_goals, away_goals, ev, alternatives)`` where ``alternatives`` are the next
    ``top_k`` ranked picks AFTER the winner (so the winner is excluded), each ``(h, a, ev)``,
    EV-sorted. NOT the mode — see module docstring.
    """
    settings = settings or get_scorelines_settings()
    k = settings.top_alternatives_k if top_k is None else top_k
    surface = expected_points(grid, phase, rules, settings=settings)
    ranked = rank_surface(surface)
    best_h, best_a, best_ev = ranked[0]
    alternatives = tuple(ranked[1 : 1 + k])
    return best_h, best_a, best_ev, alternatives


def modal_scoreline(grid: ScoreGrid) -> tuple[int, int, float]:
    """The single most-probable cell (the MODE). Exposed only for sanity panels / tests that prove
    the EV pick differs from the mode — NEVER used as the optimizer's pick."""
    best: tuple[int, int, float] | None = None
    for i, row in enumerate(grid.matrix):
        for j, p in enumerate(row):
            cand = (i, j, p)
            if best is None or _mode_key(cand) > _mode_key(best):
                best = cand
    assert best is not None  # grid validated non-empty upstream
    return best


def _mode_key(cand: tuple[int, int, float]) -> tuple[float, int, int]:
    h, a, p = cand
    return (p, -(h + a), (h - a))


def sequence_total_ev(
    picks: Sequence[tuple[int, int]],
    grids: Sequence[ScoreGrid],
    phase: Phase,
    rules: ScoringRules,
) -> float:
    """Sum of per-match E[points] for an aligned ``picks``/``grids`` sequence (no standings term)."""
    if len(picks) != len(grids):
        raise ValueError("picks and grids must be the same length")
    return sum(
        expected_points_for_pick(pick, grid, phase, rules)
        for pick, grid in zip(picks, grids, strict=True)
    )
