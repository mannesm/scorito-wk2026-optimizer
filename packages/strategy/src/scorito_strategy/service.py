"""service.py — StrategyService: orchestrates assemble + objective + the human outputs.

The single entry point WP8 ``pipeline.py`` calls last. It does NOT run WP3/WP4/WP5 — those are run
upstream and their pick lists (``ScorelinePick[]`` / ``TopscorerPick[]`` / ``ChampionPick``) plus an
optional ``standings_ev`` scalar and an optional opaque field-sim result are passed IN.

``build_entry`` assembles the validated Entry under the selected objective, stamps the objective's
``p_win_estimate`` (None for the EV path), and returns the Entry alongside the rendered fill-sheet and
sanity panel so WP8 can snapshot all three to ``docs/runs/``.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog
from scorito_contracts import (
    ChampionPick,
    Entry,
    FixtureDraw,
    Phase,
    ScoreGrid,
    ScorelinePick,
    ScoringRules,
    TopscorerPick,
)

from .assemble import assemble_entry, compute_entry_hash
from .config import StrategySettings, get_strategy_settings
from .fillsheet import render_fill_sheet
from .interface import ObjectiveContext
from .objective import get_objective
from .sanity import render_sanity_panel
from .submit import ManualFillSheetAdapter

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class StrategyOutputs:
    """The WP6 deliverable bundle handed back to WP8."""

    entry: Entry
    fill_sheet: str
    sanity_panel: str
    objective_score: float


class StrategyService:
    """Concrete WP6 assembly service."""

    def __init__(self, settings: StrategySettings | None = None) -> None:
        self.settings = settings or get_strategy_settings()

    def build_entry(
        self,
        phase: Phase,
        scorelines: list[ScorelinePick],
        topscorers: list[TopscorerPick],
        champion: ChampionPick | None,
        rules: ScoringRules,
        *,
        fixtures: FixtureDraw,
        objective: str | None = None,
        standings_ev: float | None = None,
        grids: list[ScoreGrid] | None = None,
        field_sim: object | None = None,
        model_snapshot_ref: str = "",
    ) -> StrategyOutputs:
        """Assemble the Entry under the selected objective + render the human outputs.

        ``field_sim`` is an opaque field-simulation result (upside); when provided to a ``p_win`` /
        ``expected_rank`` objective it drives ``p_win_estimate``. The MVP ``ev_points`` path ignores it.
        """
        obj_name = objective or self.settings.objective
        obj = get_objective(obj_name)  # raises UnknownObjectiveError early
        std_ev = standings_ev or 0.0

        # 1) assemble + validate (gate, counts, hash). p_win is stamped after scoring below.
        entry = assemble_entry(
            phase,
            scorelines,
            topscorers,
            champion,
            rules,
            objective=obj_name,
            fixtures=fixtures,
            standings_ev=std_ev,
            p_win_estimate=None,
            strict_rules=self.settings.strict_rules,
            model_snapshot_ref=model_snapshot_ref,
        )

        # 2) score under the objective + derive p_win_estimate (None for ev_points).
        ctx = ObjectiveContext(
            rules=rules,
            standings_ev=std_ev,
            field_sim=field_sim,
            leverage=self.settings.leverage,
        )
        score = obj.score(entry, ctx)
        p_win = obj.p_win_estimate(entry, ctx)
        if p_win is not None:
            # Re-stamp p_win_estimate and recompute the deterministic hash over the final entry.
            entry = entry.model_copy(update={"p_win_estimate": p_win, "entry_hash": ""})
            entry = entry.model_copy(update={"entry_hash": compute_entry_hash(entry)})

        # 3) render the human deliverables.
        fill_sheet = render_fill_sheet(entry, fixtures)
        sanity_panel = render_sanity_panel(entry, grids, standings_ev=std_ev)

        log.info(
            "strategy.build_entry_done",
            objective=obj_name,
            objective_score=round(score, 3),
            p_win_estimate=p_win,
        )
        return StrategyOutputs(
            entry=entry,
            fill_sheet=fill_sheet,
            sanity_panel=sanity_panel,
            objective_score=score,
        )

    def manual_adapter(self, fixtures: FixtureDraw) -> ManualFillSheetAdapter:
        """The default (manual) submission adapter bound to ``fixtures`` (ADR-0002)."""
        return ManualFillSheetAdapter(fixtures)
