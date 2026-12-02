"""Shared offline fixtures: synthetic players, anytime-scorer OddsSnapshots, real rules.

No network. Rules come from the real verified ``config/scoring_rules.yaml`` (via ScoringRules) plus
an in-memory mapping with a 64/32/16 group scale to prove ratio-robustness, and a provisional
variant for the gate test.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime

import pytest
import yaml
from scorito_contracts import (
    OddsQuote,
    OddsSnapshot,
    Player,
    Position,
    ScoringRules,
    TeamRef,
    get_settings,
)

SCORER_ANYTIME = "player_goal_scorer_anytime"


# --------------------------------------------------------------------------- teams / players


def team(iso3: str, display: str) -> TeamRef:
    return TeamRef(iso3=iso3, display=display, martj42_name=display)


@pytest.fixture
def fav() -> TeamRef:
    """A group-winning favorite (more matches / higher scoring)."""
    return team("BRA", "Brazil")


@pytest.fixture
def other() -> TeamRef:
    return team("SRB", "Serbia")


def player(
    pid: str,
    display: str,
    tref: TeamRef,
    pos: Position,
    *,
    position_source: str = "verified",
    pen: bool = False,
    setp: bool = False,
) -> Player:
    return Player(
        player_id=pid,
        display=display,
        team=tref,
        position=pos,
        position_source=position_source,
        is_penalty_taker=pen,
        is_set_piece_taker=setp,
    )


@pytest.fixture
def star_att(fav: TeamRef) -> Player:
    return player("p-att", "Star Striker", fav, Position.ATT)


@pytest.fixture
def pen_def(fav: TeamRef) -> Player:
    """Penalty-taking defender on the favorite — THE EDGE candidate."""
    return player("p-def", "Penalty Defender", fav, Position.DEF, pen=True)


@pytest.fixture
def setpiece_mid(fav: TeamRef) -> Player:
    return player("p-mid", "Setpiece Mid", fav, Position.MID, setp=True)


@pytest.fixture
def backup_gk(fav: TeamRef) -> Player:
    """A non-scoring keeper — the R8 degenerate-pick guard target."""
    return player("p-gk", "Backup Keeper", fav, Position.GK)


# --------------------------------------------------------------------------- anytime-scorer odds


def scorer_snapshot(
    match_id: str,
    yes_odds: dict[str, float],
    *,
    bookmaker: str = "pinnacle",
    overround_filler: bool = True,
) -> OddsSnapshot:
    """Build an anytime-scorer OddsSnapshot (outcome label -> YES decimal odds).

    Adds a 'Field (no scorer)' filler so the implied YES sum is a realistic ~book over-round rather
    than wildly under 1.0, exercising the multiplicative de-vig.
    """
    outcomes = dict(yes_odds)
    if overround_filler:
        outcomes.setdefault("Other Player", 4.0)
    return OddsSnapshot(
        match_id=match_id,
        pulled_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
        region="eu",
        quotes=(
            OddsQuote(market=SCORER_ANYTIME, bookmaker=bookmaker, outcomes=outcomes),
        ),
    )


@pytest.fixture
def real_rules() -> ScoringRules:
    """The real verified rules (group GK/DEF=32, MID=16, ATT=8; 6 group / 4 KO)."""
    return ScoringRules.from_yaml(get_settings().scoring_rules_path)


@pytest.fixture
def raw_rules_dict() -> dict:
    """The raw yaml mapping, for building scaled / provisional rule variants."""
    return yaml.safe_load(get_settings().scoring_rules_path.read_text())


@pytest.fixture
def rules_64_32_16(raw_rules_dict: dict) -> ScoringRules:
    """A 64/32/16 group per-goal scale (the DISPUTED 2x level) — same 4:2:1 ratio."""
    raw = copy.deepcopy(raw_rules_dict)
    raw["topscorers"]["per_goal"]["GROUP"] = {"GK": 64, "DEF": 64, "MID": 32, "ATT": 16}
    return ScoringRules.from_mapping(raw)


@pytest.fixture
def rules_provisional_count(raw_rules_dict: dict) -> ScoringRules:
    """Rules whose GROUP topscorer count is flagged provisional (gate test)."""
    raw = copy.deepcopy(raw_rules_dict)
    raw["topscorers"]["counts"]["GROUP"] = {"value": 6, "source": "provisional"}
    return ScoringRules.from_mapping(raw)
