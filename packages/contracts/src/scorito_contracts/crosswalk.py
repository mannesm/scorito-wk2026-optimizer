"""Team / player name crosswalks over committed static CSVs in data/static/.

Files (built by WP1 and committed):
  - team_crosswalk.csv : iso3,display,martj42_name,elo_name
  - players.csv        : player_id,display,team_iso3,position,position_source,
                         is_penalty_taker,is_set_piece_taker
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from .enums import Position
from .errors import PlayerResolutionError, TeamResolutionError
from .schemas import Player, TeamRef
from .settings import get_settings


def _static_dir() -> Path:
    return get_settings().static_dir


@lru_cache
def load_teams(path: str | None = None) -> tuple[TeamRef, ...]:
    p = Path(path) if path else _static_dir() / "team_crosswalk.csv"
    if not p.exists():
        return ()
    out: list[TeamRef] = []
    with p.open(newline="") as f:
        for row in csv.DictReader(f):
            out.append(
                TeamRef(
                    iso3=row["iso3"].strip(),
                    display=row["display"].strip(),
                    martj42_name=row["martj42_name"].strip(),
                    elo_name=(row.get("elo_name") or "").strip() or None,
                )
            )
    return tuple(out)


def _team_index() -> dict[str, TeamRef]:
    idx: dict[str, TeamRef] = {}
    for t in load_teams():
        for key in (t.iso3, t.display, t.martj42_name, t.elo_name):
            if key:
                idx[key.lower()] = t
    return idx


def resolve_team(name: str) -> TeamRef:
    idx = _team_index()
    key = name.strip().lower()
    # Tolerate "&" vs "and" spelling differences across sources: The Odds API spells it
    # "Bosnia & Herzegovina"; the crosswalk has "Bosnia and Herzegovina". Try both directions.
    for cand in (key, key.replace(" & ", " and "), key.replace(" and ", " & ")):
        t = idx.get(cand)
        if t is not None:
            return t
    raise TeamResolutionError(f"Unknown team {name!r} (add it to data/static/team_crosswalk.csv).")


@lru_cache
def load_players(path: str | None = None) -> tuple[Player, ...]:
    p = Path(path) if path else _static_dir() / "players.csv"
    if not p.exists():
        return ()
    teams = {t.iso3: t for t in load_teams()}
    out: list[Player] = []
    with p.open(newline="") as f:
        for row in csv.DictReader(f):
            team = teams.get(row["team_iso3"].strip())
            if team is None:
                raise PlayerResolutionError(
                    f"Player {row.get('display')!r} references unknown team {row.get('team_iso3')!r}."
                )
            out.append(
                Player(
                    player_id=row["player_id"].strip(),
                    display=row["display"].strip(),
                    team=team,
                    position=Position(row["position"].strip()),
                    position_source=(row.get("position_source") or "provisional").strip(),
                    is_penalty_taker=str(row.get("is_penalty_taker", "")).strip().lower()
                    in {"1", "true", "yes"},
                    is_set_piece_taker=str(row.get("is_set_piece_taker", "")).strip().lower()
                    in {"1", "true", "yes"},
                )
            )
    return tuple(out)
