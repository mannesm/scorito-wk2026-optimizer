"""submit.py — submission adapters (D1 / ADR-0002: manual now, auto-submit later).

Scorito has no CSV/bulk import and no public API, so the default deliverable is a human-readable
fill-sheet the user types into the web/app — submission method is "decide later" (ADR-0002).

  - ``ManualFillSheetAdapter`` (MVP): renders the fill-sheet and returns it as the artifact, marking
    ``submitted=False`` (a human must enter it). This is the shipped path for 2026-06-11.
  - ``PlaywrightAdapter`` (FUTURE stub): a placeholder behind the same Protocol; ``submit`` raises a
    clear NotImplementedError so it can never silently pretend to have submitted.
"""

from __future__ import annotations

import structlog
from scorito_contracts import Entry, FixtureDraw

from .fillsheet import render_fill_sheet
from .interface import SubmissionResult

log = structlog.get_logger(__name__)


class ManualFillSheetAdapter:
    """MVP adapter: renders the fill-sheet for manual entry. Does NOT auto-submit."""

    name = "manual_fill_sheet"

    def __init__(self, draw: FixtureDraw) -> None:
        self._draw = draw

    def submit(self, entry: Entry) -> SubmissionResult:
        sheet = render_fill_sheet(entry, self._draw)
        log.info(
            "strategy.manual_fill_sheet",
            phase=entry.phase.value,
            entry_hash=entry.entry_hash,
            action="rendered fill-sheet; enter it by hand in the Scorito app before the deadline",
        )
        return SubmissionResult(
            method=self.name,
            submitted=False,
            artifact=sheet,
            note="Manual entry required — Scorito has no import/API (ADR-0002). Submit by hand.",
        )


class PlaywrightAdapter:
    """FUTURE stub: auto-submit via Playwright. Not built for the deadline."""

    name = "playwright"

    def submit(self, entry: Entry) -> SubmissionResult:  # pragma: no cover - documented stub
        raise NotImplementedError(
            "PlaywrightAdapter is a post-deadline upside layer (ADR-0002). "
            "Use ManualFillSheetAdapter for the GROUP submission."
        )
