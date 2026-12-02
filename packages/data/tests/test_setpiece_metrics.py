"""Offline tests for the set-piece metric crosswalk + assembly (PURE — no network)."""

from __future__ import annotations

from typing import cast

import pandas as pd
from scorito_data.setpiece_metrics import (
    JOINED_COLS,
    TRUSTED_CONFIDENCE,
    CrosswalkMatch,
    SquadPlayer,
    UnderstatPlayer,
    _index_understat,
    assemble_joined_table,
    coverage_report,
    match_squad_player,
    normalize_name,
)
from scorito_data.understat import SituationGoals

# ----------------------------------------------------------------- name normalisation


def test_normalize_strips_accents_and_case() -> None:
    assert normalize_name("Mbappé") == "mbappe"
    assert normalize_name("Vítor Roque") == "vitor roque"
    assert normalize_name("Ødegaard") == "odegaard"
    assert normalize_name("Müller") == "muller"


def test_normalize_drops_junior_noise_token() -> None:
    assert normalize_name("Vinícius Júnior") == "vinicius"
    assert normalize_name("Vinicius Jr") == "vinicius"
    # both collapse to the same key
    assert normalize_name("Vinícius Júnior") == normalize_name("Vinicius Jr")


def test_normalize_collapses_punctuation_and_whitespace() -> None:
    assert normalize_name("  N'Golo   Kanté ") == "n golo kante"
    assert normalize_name("João Félix") == "joao felix"


# ----------------------------------------------------------------- matcher


def _us(uid: str, name: str, club: str, pos: str = "ATT", season: str = "2025") -> UnderstatPlayer:
    return UnderstatPlayer(uid, name, club, pos, "ENG-Premier League", season)


def test_match_exact_unique() -> None:
    records = [_us("1", "Erling Haaland", "Manchester City", "ATT")]
    index = _index_understat(records)
    squad = SquadPlayer("NOR_haaland", "Erling Haaland", "NOR", "ATT")
    m = match_squad_player(squad, index)
    assert m.understat_id == "1"
    assert m.method == "exact_unique"
    assert m.match_confidence == 1.0
    assert m.source_club == "Manchester City"


def test_match_accent_insensitive_exact() -> None:
    records = [_us("2", "Kylian Mbappé", "Real Madrid", "ATT")]
    index = _index_understat(records)
    squad = SquadPlayer("FRA_mbappe", "Kylian Mbappe", "FRA", "ATT")
    m = match_squad_player(squad, index)
    assert m.understat_id == "2"
    assert m.method == "exact_unique"


def test_match_same_name_disambiguated_by_position() -> None:
    # two players literally named the same; squad player is a DEF -> the DEF wins
    records = [
        _us("10", "Danilo", "Juventus", "DEF"),
        _us("11", "Danilo", "Nottingham Forest", "MID"),
    ]
    index = _index_understat(records)
    squad = SquadPlayer("BRA_danilo", "Danilo", "BRA", "DEF")
    m = match_squad_player(squad, index)
    assert m.understat_id == "10"
    assert m.method == "exact_pos"
    assert m.match_confidence == 0.9


def test_match_gk_never_matches_outfield() -> None:
    records = [_us("20", "John Smith", "Some FC", "ATT")]
    index = _index_understat(records)
    squad = SquadPlayer("X_gk", "John Smith", "USA", "GK")
    m = match_squad_player(squad, index)
    # the only candidate is class-incompatible (GK vs ATT) -> refuse the join (R8), no fabricated link.
    assert m.understat_id is None
    assert m.method == "none"
    assert m.match_confidence == 0.0


def test_match_ambiguous_same_position_low_confidence() -> None:
    records = [
        _us("30", "Bruno", "Club A", "MID"),
        _us("31", "Bruno", "Club B", "MID"),
    ]
    index = _index_understat(records)
    squad = SquadPlayer("X_bruno", "Bruno", "BRA", "MID")
    m = match_squad_player(squad, index)
    assert m.method == "exact_ambiguous"
    assert m.match_confidence == 0.5
    assert m.understat_id in {"30", "31"}


def test_match_fuzzy_within_threshold() -> None:
    records = [_us("40", "Gabriel Martinelli", "Arsenal", "ATT")]
    index = _index_understat(records)
    # missing one letter -> fuzzy
    squad = SquadPlayer("BRA_martinelli", "Gabriel Martineli", "BRA", "ATT")
    m = match_squad_player(squad, index)
    assert m.understat_id == "40"
    assert m.method == "fuzzy"
    assert 0.0 < m.match_confidence <= 0.75


def test_match_token_subset_extra_surname() -> None:
    # Understat carries an EXTRA surname token (real case: 'Kylian Mbappe-Lottin').
    records = [_us("70", "Kylian Mbappe-Lottin", "Real Madrid", "ATT")]
    index = _index_understat(records)
    squad = SquadPlayer("FRA_mbappe", "Kylian Mbappé", "FRA", "ATT")
    m = match_squad_player(squad, index)
    assert m.understat_id == "70"
    assert m.method == "token_subset"
    assert m.match_confidence == 0.85


def test_match_token_subset_dropped_junior() -> None:
    # squad 'Vinícius Júnior' -> norm 'vinicius'; Understat 'Vinicius Junior' -> 'vinicius' (junior is
    # noise) so this is actually an EXACT hit, not subset. Use a non-noise extra token to test subset.
    records = [_us("71", "Rodrygo Silva Goes", "Real Madrid", "ATT")]
    index = _index_understat(records)
    squad = SquadPlayer("BRA_rodrygo", "Rodrygo Goes", "BRA", "ATT")
    m = match_squad_player(squad, index)
    assert m.understat_id == "71"
    assert m.method == "token_subset"


def test_match_token_subset_ambiguous_defers() -> None:
    # two DIFFERENT players both supersets of the squad tokens with shared surname -> not unique ->
    # token_subset declines (falls through to fuzzy/none), never a confident wrong join (R8).
    records = [
        _us("80", "Carlos Silva Santos", "Club A", "ATT"),
        _us("81", "Carlos Pereira Santos", "Club B", "ATT"),
    ]
    index = _index_understat(records)
    squad = SquadPlayer("X_carlos", "Carlos Santos", "BRA", "ATT")
    m = match_squad_player(squad, index)
    assert m.method != "token_subset"


def test_match_no_candidate_returns_none() -> None:
    records = [_us("50", "Erling Haaland", "Manchester City", "ATT")]
    index = _index_understat(records)
    squad = SquadPlayer("X_nobody", "Completely Different Person", "USA", "MID")
    m = match_squad_player(squad, index)
    assert m.understat_id is None
    assert m.method == "none"
    assert m.match_confidence == 0.0


def test_fuzzy_matches_never_reach_trusted_confidence() -> None:
    # R8 consumer contract: a fuzzy join is a spelling guess and must stay BELOW TRUSTED_CONFIDENCE so
    # downstream EV gating drops it. CONF_FUZZY (0.75) * any ratio (<=1) < 0.85.
    records = [_us("90", "Gabriel Martinelli", "Arsenal", "ATT")]
    index = _index_understat(records)
    squad = SquadPlayer("BRA_m", "Gabriel Martineli", "BRA", "ATT")
    m = match_squad_player(squad, index)
    assert m.method == "fuzzy"
    assert m.match_confidence < TRUSTED_CONFIDENCE


def test_match_dedupes_same_id_across_seasons() -> None:
    # same understat id in two seasons -> still one distinct player -> exact_unique
    records = [
        _us("60", "Harry Kane", "Bayern Munich", "ATT", season="2025"),
        _us("60", "Harry Kane", "Bayern Munich", "ATT", season="2024"),
    ]
    index = _index_understat(records)
    squad = SquadPlayer("ENG_kane", "Harry Kane", "ENG", "ATT")
    m = match_squad_player(squad, index)
    assert m.understat_id == "60"
    assert m.method == "exact_unique"


# ----------------------------------------------------------------- table assembly


def test_assemble_joined_table_matched_and_unmatched() -> None:
    squad = [
        SquadPlayer("NOR_haaland", "Erling Haaland", "NOR", "ATT"),
        SquadPlayer("USA_unknown", "Nobody Here", "USA", "MID"),
    ]
    matches = [
        CrosswalkMatch("NOR_haaland", "8260", "Erling Haaland", "Manchester City", 1.0, "exact_unique"),
        CrosswalkMatch("USA_unknown", None, None, None, 0.0, "none"),
    ]
    stats_by_id = {
        "8260": {
            "pen_goals": 3,
            "goals": 27,
            "minutes": 2979,
            "npxg": 25.75,
            "xg": 28.8,
            "shots": 125,
            "season": "2025",
        }
    }
    situation_by_id = {
        "8260": SituationGoals("8260", "2025", pen_goals=3, pkatt=4, fk_goals=0, fk_shots=1,
                               setpiece_goals=0, setpiece_shots=17),
    }
    df = assemble_joined_table(squad, matches, stats_by_id, situation_by_id)
    assert list(df.columns) == JOINED_COLS
    haaland = df[df["player_id"] == "NOR_haaland"].iloc[0]
    assert haaland["pk"] == 3
    assert haaland["pkatt"] == 4
    assert haaland["gls"] == 27
    assert haaland["min"] == 2979
    assert haaland["setpiece_goals"] == 0
    assert haaland["fk_goals"] == 0
    # ck/fk (taker counts) are always NULL this phase (FBref blocked)
    assert pd.isna(haaland["ck"])
    assert pd.isna(haaland["fk"])
    # unmatched -> null metrics, never fabricated
    unknown = df[df["player_id"] == "USA_unknown"].iloc[0]
    assert pd.isna(unknown["understat_id"])
    assert pd.isna(unknown["pk"])
    assert unknown["match_method"] == "none"


def test_coverage_report_rates() -> None:
    df = pd.DataFrame(
        [
            {"player_id": "a", "team_iso3": "ESP", "understat_id": "1"},
            {"player_id": "b", "team_iso3": "ESP", "understat_id": None},
            {"player_id": "c", "team_iso3": "FRA", "understat_id": "2"},
        ]
    )
    rep = coverage_report(df)
    assert rep["total_players"] == 3
    assert rep["matched"] == 2
    per_team = cast("dict[str, dict[str, object]]", rep["per_team"])
    assert per_team["ESP"]["rate"] == 0.5
    assert per_team["FRA"]["rate"] == 1.0
    strong = cast("dict[str, object]", rep["strong_teams"])
    assert "ESP" in strong and "FRA" in strong


def test_load_setpiece_metrics_missing_raises(tmp_path) -> None:  # noqa: ANN001
    import pytest
    from scorito_data import SetpieceMetricsMissingError, load_setpiece_metrics

    with pytest.raises(SetpieceMetricsMissingError, match="fetch_setpiece_metrics"):
        load_setpiece_metrics(tmp_path / "nope.csv")


def test_load_setpiece_metrics_reads_by_player_id(tmp_path) -> None:  # noqa: ANN001
    from scorito_data import load_setpiece_metrics

    f = tmp_path / "m.csv"
    f.write_text("player_id,pk\nAAA_x,3\n")
    assert load_setpiece_metrics(f)["AAA_x"]["pk"] == "3"
