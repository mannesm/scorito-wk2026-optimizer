"""Offline tests for the curated national-team penalty / set-piece taker resolution + emission.

No network, no I/O against the real static CSVs (fixtures only): yaml load, team/name resolution incl.
an unresolved path, penalty_takers.csv emission (primary 0.75 / backup 0.20, conversion from metrics vs
default), and the players.csv flag regeneration (curated + the TRUSTED-setpiece aerial-threat secondary).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from scorito_data.errors import DataError
from scorito_data.national_takers import (
    DEFAULT_CONVERSION,
    FLAG_SOURCE,
    ROLE_PENALTY_BACKUP,
    ROLE_PENALTY_PRIMARY,
    ROLE_SET_PIECE,
    apply_curated_flags,
    build_penalty_taker_rows,
    conversion_for,
    emit_penalty_takers_csv,
    load_national_takers,
    resolve_takers,
    resolve_team_iso3,
)

# --------------------------------------------------------------------------- fixtures (in-memory)

_YAML = """
meta:
  source: rotowire-2026-setpiece-takers
  default_confidence: 0.85
  p_taker_primary: 0.75
  p_taker_backup: 0.20
teams:
  - team: Spain
    penalty_primary: Mikel Oyarzabal
    penalty_backup: Lamine Yamal
    free_kick: Lamine Yamal
    corner: Pedri
  - team: Bosnia-Herzegovina
    penalty_primary: Kerim Alajbegovic
    free_kick: Kerim Alajbegovic
  - team: Jordan
    penalty_primary: Ali Olwan
    penalty_backup: Mousa Tamari
    free_kick: Mousa Tamari
  - team: Atlantis
    penalty_primary: Some Ghost
"""

# team_crosswalk dict rows (display = the YAML team name except Bosnia which needs the alias)
_TEAM_ROWS = [
    {"iso3": "ESP", "display": "Spain", "martj42_name": "Spain", "elo_name": "Spain"},
    {
        "iso3": "BIH",
        "display": "Bosnia and Herzegovina",
        "martj42_name": "Bosnia and Herzegovina",
        "elo_name": "Bosnia and Herzegovina",
    },
    {"iso3": "JOR", "display": "Jordan", "martj42_name": "Jordan", "elo_name": "Jordan"},
]

# players.csv dict rows. Note accent variants + a fuzzy name (Musa Al-Taamari vs YAML 'Mousa Tamari').
_PLAYER_ROWS = [
    {"player_id": "ESP_mikel_oyarzabal", "display": "Mikel Oyarzabal", "team_iso3": "ESP",
     "position": "ATT", "position_source": "provisional", "is_penalty_taker": "false",
     "is_set_piece_taker": "false", "flag_source": ""},
    {"player_id": "ESP_lamine_yamal", "display": "Lamine Yamal", "team_iso3": "ESP",
     "position": "ATT", "position_source": "provisional", "is_penalty_taker": "false",
     "is_set_piece_taker": "false", "flag_source": ""},
    {"player_id": "ESP_pedri", "display": "Pedri", "team_iso3": "ESP",
     "position": "MID", "position_source": "provisional", "is_penalty_taker": "false",
     "is_set_piece_taker": "false", "flag_source": ""},
    # an ESP defender who is a genuine aerial threat (TRUSTED setpiece_goals>=2) but NOT a curated taker
    {"player_id": "ESP_aymeric_laporte", "display": "Aymeric Laporte", "team_iso3": "ESP",
     "position": "DEF", "position_source": "provisional", "is_penalty_taker": "false",
     "is_set_piece_taker": "false", "flag_source": ""},
    {"player_id": "BIH_kerim_alajbegovic", "display": "Kerim Alajbegović", "team_iso3": "BIH",
     "position": "MID", "position_source": "provisional", "is_penalty_taker": "false",
     "is_set_piece_taker": "false", "flag_source": ""},
    {"player_id": "JOR_ali_olwan", "display": "Ali Olwan", "team_iso3": "JOR",
     "position": "ATT", "position_source": "provisional", "is_penalty_taker": "false",
     "is_set_piece_taker": "false", "flag_source": ""},
    {"player_id": "JOR_musa_al_taamari", "display": "Musa Al-Taamari", "team_iso3": "JOR",
     "position": "ATT", "position_source": "provisional", "is_penalty_taker": "false",
     "is_set_piece_taker": "false", "flag_source": ""},
]

# metrics: Oyarzabal has TRUSTED pk/pkatt with pkatt>=3 (measured conversion); Yamal trusted but pkatt<3
# (default conversion); Laporte trusted with setpiece_goals>=2 (the aerial-threat secondary).
_METRICS = {
    "ESP_mikel_oyarzabal": {"understat_id": "1", "match_confidence": "1.0", "pk": "6", "pkatt": "8",
                            "setpiece_goals": "0"},
    "ESP_lamine_yamal": {"understat_id": "2", "match_confidence": "1.0", "pk": "1", "pkatt": "1",
                         "setpiece_goals": "0"},
    "ESP_aymeric_laporte": {"understat_id": "3", "match_confidence": "1.0", "pk": "0", "pkatt": "0",
                            "setpiece_goals": "3"},
}


@pytest.fixture
def yaml_path(tmp_path: Path) -> Path:
    p = tmp_path / "national_takers.yaml"
    p.write_text(_YAML)
    return p


# --------------------------------------------------------------------------- yaml load


def test_load_national_takers(yaml_path: Path) -> None:
    takers = load_national_takers(yaml_path)
    assert takers.p_taker_primary == 0.75
    assert takers.p_taker_backup == 0.20
    assert len(takers.teams) == 4
    spain = takers.teams[0]
    assert spain.team == "Spain"
    assert spain.penalty_primary == "Mikel Oyarzabal"
    assert spain.penalty_backup == "Lamine Yamal"
    bih = takers.teams[1]
    assert bih.penalty_backup is None  # absent backup -> None


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        load_national_takers(tmp_path / "nope.yaml")


def test_load_no_teams_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("meta:\n  p_taker_primary: 0.75\n")
    with pytest.raises(DataError):
        load_national_takers(p)


# --------------------------------------------------------------------------- team resolution


def test_resolve_team_exact_and_alias() -> None:
    idx = {}
    for r in _TEAM_ROWS:
        for col in ("iso3", "display", "martj42_name", "elo_name"):
            idx[str(r[col]).lower()] = r["iso3"]
    assert resolve_team_iso3("Spain", idx) == "ESP"
    # alias: YAML 'Bosnia-Herzegovina' -> crosswalk 'Bosnia and Herzegovina'
    assert resolve_team_iso3("Bosnia-Herzegovina", idx) == "BIH"
    assert resolve_team_iso3("Atlantis", idx) is None


# --------------------------------------------------------------------------- name resolution


def test_resolve_takers_exact_alias_fuzzy_and_unresolved(yaml_path: Path) -> None:
    takers = load_national_takers(yaml_path)
    res = resolve_takers(takers, _PLAYER_ROWS, _TEAM_ROWS)

    resolved = {(r.team_iso3, r.role, r.player_id) for r in res.resolved}
    # exact (accent-folded) ESP primary/backup
    assert ("ESP", ROLE_PENALTY_PRIMARY, "ESP_mikel_oyarzabal") in resolved
    assert ("ESP", ROLE_PENALTY_BACKUP, "ESP_lamine_yamal") in resolved
    # accent-folded BIH (Kerim Alajbegović vs YAML Kerim Alajbegovic)
    assert ("BIH", ROLE_PENALTY_PRIMARY, "BIH_kerim_alajbegovic") in resolved
    # SAME-TEAM guarded fuzzy: 'Mousa Tamari' -> 'Musa Al-Taamari' within JOR only
    jor_backup = [r for r in res.resolved if r.team_iso3 == "JOR" and r.role == ROLE_PENALTY_BACKUP]
    assert len(jor_backup) == 1
    assert jor_backup[0].player_id == "JOR_musa_al_taamari"
    assert jor_backup[0].method == "fuzzy_same_team"

    # unresolved: Atlantis team itself does not resolve -> its taker is reported, never guessed
    assert any(u.team == "Atlantis" and u.reason == "team_unresolved" for u in res.unresolved)
    # and we NEVER cross-team matched 'Some Ghost' onto any roster player
    assert all(r.name != "Some Ghost" for r in res.resolved)


def test_no_cross_team_fuzzy() -> None:
    """A taker name close to a player on ANOTHER team must NOT resolve (team is fixed first)."""
    from scorito_data.national_takers import NationalTakers, TakerEntry

    # 'Musa Al-Taamari' is a JOR player, but here it is listed under Spain.
    takers = NationalTakers(
        p_taker_primary=0.75, p_taker_backup=0.20, default_confidence=0.85, source="t",
        teams=(
            TakerEntry(
                team="Spain", penalty_primary="Musa Al-Taamari",
                penalty_backup=None, free_kick=None, corner=None,
            ),
        ),
    )
    res = resolve_takers(takers, _PLAYER_ROWS, _TEAM_ROWS)
    # NOT on the Spain roster -> dropped + reported, never matched to the JOR player.
    assert not res.resolved
    assert any(u.team == "Spain" and u.name == "Musa Al-Taamari" for u in res.unresolved)


# --------------------------------------------------------------------------- conversion from metrics


def test_conversion_measured_vs_default() -> None:
    # Oyarzabal: pk=6, pkatt=8 (>=3, trusted) -> 0.75 measured
    assert conversion_for("ESP_mikel_oyarzabal", _METRICS) == pytest.approx(6 / 8)
    # Yamal: pkatt=1 (<3) -> default, NOT 1/1=100% (noise guard)
    assert conversion_for("ESP_lamine_yamal", _METRICS) == DEFAULT_CONVERSION
    # unknown player -> default
    assert conversion_for("ESP_pedri", _METRICS) == DEFAULT_CONVERSION


# --------------------------------------------------------------------------- penalty_takers.csv


def test_build_penalty_taker_rows_probs_and_conversion(yaml_path: Path) -> None:
    takers = load_national_takers(yaml_path)
    res = resolve_takers(takers, _PLAYER_ROWS, _TEAM_ROWS)
    rows = build_penalty_taker_rows(res, takers, _METRICS)
    by = {(r.player_id, r.role): r for r in rows}

    # primary -> p_taker 0.75; measured conversion 6/8
    prim = by[("ESP_mikel_oyarzabal", ROLE_PENALTY_PRIMARY)]
    assert prim.p_taker == pytest.approx(0.75)
    assert prim.conversion == pytest.approx(6 / 8)
    assert prim.source == FLAG_SOURCE
    # backup -> p_taker 0.20; default conversion (pkatt<3)
    back = by[("ESP_lamine_yamal", ROLE_PENALTY_BACKUP)]
    assert back.p_taker == pytest.approx(0.20)
    assert back.conversion == pytest.approx(DEFAULT_CONVERSION)
    # set_piece row -> p_taker None
    sp = by[("ESP_pedri", ROLE_SET_PIECE)]
    assert sp.p_taker is None


def test_emit_penalty_takers_csv_roundtrip(yaml_path: Path, tmp_path: Path) -> None:
    import csv as _csv

    takers = load_national_takers(yaml_path)
    res = resolve_takers(takers, _PLAYER_ROWS, _TEAM_ROWS)
    rows = build_penalty_taker_rows(res, takers, _METRICS)
    out = emit_penalty_takers_csv(rows, tmp_path / "penalty_takers.csv")
    parsed = list(_csv.DictReader(out.open(newline="")))
    assert parsed
    assert set(parsed[0].keys()) == {"player_id", "team_iso3", "role", "p_taker", "conversion", "source"}
    prim = next(r for r in parsed if r["player_id"] == "ESP_mikel_oyarzabal"
                and r["role"] == ROLE_PENALTY_PRIMARY)
    assert prim["p_taker"] == "0.75"
    assert prim["source"] == FLAG_SOURCE
    # set_piece p_taker serialises empty
    sp = next(r for r in parsed if r["role"] == ROLE_SET_PIECE)
    assert sp["p_taker"] == ""


# --------------------------------------------------------------------------- players.csv flag regen


def test_apply_curated_flags_penalty_setpiece_and_aerial() -> None:
    from scorito_data.national_takers import NationalTakers, TakerEntry

    takers = NationalTakers(
        p_taker_primary=0.75, p_taker_backup=0.20, default_confidence=0.85, source="t",
        teams=(
            TakerEntry("Spain", "Mikel Oyarzabal", "Lamine Yamal", "Lamine Yamal", "Pedri"),
        ),
    )
    res = resolve_takers(takers, _PLAYER_ROWS, _TEAM_ROWS)
    updated, review = apply_curated_flags(_PLAYER_ROWS, res, _METRICS)
    by_id = {r["player_id"]: r for r in updated}

    # penalty primary + backup -> is_penalty_taker
    assert by_id["ESP_mikel_oyarzabal"]["is_penalty_taker"] == "true"
    assert by_id["ESP_lamine_yamal"]["is_penalty_taker"] == "true"
    assert by_id["ESP_mikel_oyarzabal"]["flag_source"] == FLAG_SOURCE
    # curated free_kick/corner -> is_set_piece_taker (Yamal free_kick, Pedri corner)
    assert by_id["ESP_lamine_yamal"]["is_set_piece_taker"] == "true"
    assert by_id["ESP_pedri"]["is_set_piece_taker"] == "true"
    assert by_id["ESP_pedri"]["is_penalty_taker"] == "false"
    # AERIAL-THREAT secondary: Laporte has TRUSTED setpiece_goals>=2 but is NOT a curated taker
    assert by_id["ESP_aymeric_laporte"]["is_set_piece_taker"] == "true"
    assert by_id["ESP_aymeric_laporte"]["is_penalty_taker"] == "false"
    assert by_id["ESP_aymeric_laporte"]["flag_source"] == FLAG_SOURCE
    laporte_rev = next(r for r in review if r.player_id == "ESP_aymeric_laporte")
    assert "aerial_threat" in laporte_rev.roles
    # an unflagged player has empty flag_source + false flags
    assert by_id["JOR_ali_olwan"]["flag_source"] == ""
    assert by_id["JOR_ali_olwan"]["is_penalty_taker"] == "false"
    # position is NEVER touched
    assert by_id["ESP_aymeric_laporte"]["position"] == "DEF"


def test_apply_curated_flags_idempotent() -> None:
    from scorito_data.national_takers import NationalTakers, TakerEntry

    takers = NationalTakers(
        p_taker_primary=0.75, p_taker_backup=0.20, default_confidence=0.85, source="t",
        teams=(TakerEntry("Spain", "Mikel Oyarzabal", "Lamine Yamal", "Lamine Yamal", "Pedri"),),
    )
    res = resolve_takers(takers, _PLAYER_ROWS, _TEAM_ROWS)
    once, _ = apply_curated_flags(_PLAYER_ROWS, res, _METRICS)
    twice, _ = apply_curated_flags(once, res, _METRICS)
    assert once == twice
