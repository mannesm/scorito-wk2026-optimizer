"""sanity.py — the human sanity panel (WP6 AC7).

Renders three sections so a human can sanity-check the entry before typing it in:

  1. COMPONENT POINT BUDGET — expected points by component (match / standings / topscorer /
     champion) + the total. The budget MUST sum to ``entry.expected_total_points`` (asserted in tests).
     This surfaces the point-budget hierarchy from the research brief (72x45 match >> 12x100
     standings >> topscorers >> 250 champion).
  2. TOP ALTERNATIVES PER MATCH — from ``ScorelinePick.top_alternatives`` (the runner-up scorelines
     and their EV) so the human sees how marginal each pick was.
  3. WHERE WE DIFFER FROM CHALK — matches where our pick differs from the modal / most-likely
     scoreline. The modal scoreline is taken from an optional ``ScoreGrid`` per match (arg-max cell);
     when no grids are supplied, this is reported as "no grids supplied" rather than silently empty.

Deterministic text; no LLM (WP6 spec §4: prefer templated, reproducible, diffable text).
"""

from __future__ import annotations

from scorito_contracts import Entry, ScoreGrid

# Standings EV is not attributable to a single scoreline, so it is passed in as a scalar
# (the same value folded into expected_total_points by the assembler).
_BUDGET_HEADER = "COMPONENT POINT BUDGET"
_ALTS_HEADER = "TOP ALTERNATIVES PER MATCH"
_CHALK_HEADER = "WHERE WE DIFFER FROM CHALK"


def component_budget(entry: Entry, *, standings_ev: float = 0.0) -> dict[str, float]:
    """Expected points by component + the total (the budget that must sum to the entry total)."""
    match_ev = sum(s.expected_points for s in entry.scorelines)
    topscorer_ev = sum(t.expected_points for t in entry.topscorers)
    champion_ev = entry.champion.expected_points if entry.champion is not None else 0.0
    total = match_ev + standings_ev + topscorer_ev + champion_ev
    return {
        "match": match_ev,
        "standings": standings_ev,
        "topscorer": topscorer_ev,
        "champion": champion_ev,
        "total": total,
    }


def _modal_cell(grid: ScoreGrid) -> tuple[int, int]:
    """The most-likely (arg-max) scoreline cell of a grid (chalk)."""
    best = (0, 0)
    best_p = -1.0
    for h, row in enumerate(grid.matrix):
        for a, p in enumerate(row):
            if p > best_p:
                best_p = p
                best = (h, a)
    return best


def render_sanity_panel(
    entry: Entry,
    grids: list[ScoreGrid] | None = None,
    *,
    standings_ev: float = 0.0,
) -> str:
    """Render the 3-section sanity panel (deterministic text)."""
    grids = grids or []
    grid_by_id = {g.match_id: g for g in grids}
    lines: list[str] = []

    # 1) component budget
    budget = component_budget(entry, standings_ev=standings_ev)
    lines.append(_BUDGET_HEADER)
    lines.append("-" * len(_BUDGET_HEADER))
    for key in ("match", "standings", "topscorer", "champion"):
        lines.append(f"  {key:<12} {budget[key]:>12.2f}")
    lines.append(f"  {'TOTAL':<12} {budget['total']:>12.2f}")
    lines.append(f"  (entry.expected_total_points = {entry.expected_total_points:.2f})")
    lines.append("")

    # 2) top alternatives per match
    lines.append(_ALTS_HEADER)
    lines.append("-" * len(_ALTS_HEADER))
    for s in entry.scorelines:
        alt_txt = (
            ", ".join(f"{h}-{a} (EV {ev:.1f})" for (h, a, ev) in s.top_alternatives)
            if s.top_alternatives
            else "(none)"
        )
        lines.append(
            f"  {s.match_id:<14} pick {s.home_goals}-{s.away_goals} "
            f"(EV {s.expected_points:.1f})  alts: {alt_txt}"
        )
    lines.append("")

    # 3) where we differ from chalk
    lines.append(_CHALK_HEADER)
    lines.append("-" * len(_CHALK_HEADER))
    if not grid_by_id:
        lines.append("  (no grids supplied — cannot compute the modal/chalk scoreline)")
    else:
        differ = 0
        for s in entry.scorelines:
            g = grid_by_id.get(s.match_id)
            if g is None:
                continue
            mh, ma = _modal_cell(g)
            if (mh, ma) != (s.home_goals, s.away_goals):
                differ += 1
                lines.append(
                    f"  {s.match_id:<14} pick {s.home_goals}-{s.away_goals} "
                    f"vs chalk {mh}-{ma}  (p_pick={g.p_exact(s.home_goals, s.away_goals):.3f}, "
                    f"p_chalk={g.p_exact(mh, ma):.3f})"
                )
        if differ == 0:
            lines.append("  (every pick equals the modal/chalk scoreline)")
    lines.append("")
    return "\n".join(lines)
