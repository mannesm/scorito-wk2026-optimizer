"""Enumerations shared across packages."""

from __future__ import annotations

from enum import StrEnum


class Position(StrEnum):
    """Scorito topscorer multiplier classes."""

    GK = "GK"
    DEF = "DEF"
    MID = "MID"
    ATT = "ATT"


class Phase(StrEnum):
    """Scorito's 6 phases: group + 5 knockout rounds (finalerondes)."""

    GROUP = "GROUP"
    R32 = "R32"  # zestiende finale
    R16 = "R16"  # achtste finale
    QF = "QF"  # kwartfinale
    SF = "SF"  # halve finale
    FINAL = "FINAL"  # finale

    @property
    def round_index(self) -> int:
        """1 for GROUP .. 6 for FINAL — Scorito values are linear in this index."""
        return {
            Phase.GROUP: 1,
            Phase.R32: 2,
            Phase.R16: 3,
            Phase.QF: 4,
            Phase.SF: 5,
            Phase.FINAL: 6,
        }[self]


class Confidence(StrEnum):
    """Provenance of a value that feeds the objective."""

    VERIFIED = "verified"  # confirmed from the in-app Scorito rules / a primary source
    PROVISIONAL = "provisional"  # third-party / inferred — the optimizer must not silently trust


class MarketKey(StrEnum):
    H2H = "h2h"
    H2H_3WAY = "h2h_3_way"
    TOTALS = "totals"
    SPREADS = "spreads"
    BTTS = "btts"
    SCORER_ANYTIME = "player_goal_scorer_anytime"
    OUTRIGHTS = "outrights"  # tournament-winner futures (one event, outcomes = teams)


class Region(StrEnum):
    EU = "eu"
    UK = "uk"
    US = "us"
    AU = "au"


class GridSource(StrEnum):
    MARKET = "market"  # de-vigged odds inversion (primary)
    HISTORY = "history"  # penaltyblog Dixon-Coles fallback
    BLEND = "blend"
