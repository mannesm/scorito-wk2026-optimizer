"""The committed static data files (team_crosswalk.csv, players.csv) load + resolve cleanly."""

from __future__ import annotations

from scorito_contracts import Position, load_players, load_teams, resolve_team


def test_team_crosswalk_has_48_teams() -> None:
    teams = load_teams()
    assert len(teams) == 48
    iso3s = {t.iso3 for t in teams}
    assert len(iso3s) == 48  # all unique
    # hosts present
    for code in ("MEX", "CAN", "USA"):
        assert code in iso3s


def test_resolve_team_by_martj42_name() -> None:
    # martj42 uses these exact strings; resolve must succeed
    for name in ("Czech Republic", "DR Congo", "Ivory Coast", "South Korea", "United States", "Curaçao"):
        t = resolve_team(name)
        assert t.iso3


def test_players_csv_loads_and_maps_positions() -> None:
    players = load_players()
    assert len(players) > 1000  # full 48-team scrape
    teams = {p.team.iso3 for p in players}
    assert len(teams) == 48
    for p in players:
        assert isinstance(p.position, Position)
    # all four classes represented
    classes = {p.position for p in players}
    assert classes == {Position.GK, Position.DEF, Position.MID, Position.ATT}
