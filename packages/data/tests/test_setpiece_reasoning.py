"""Offline tests for the set-piece / penalty threat REASONING (the LLM is mocked).

Covers: dossier assembly DROPS sub-0.85 (fuzzy/unmatched) rows but still lists the player; the prompt
includes the MEASURED numbers + constrains to the roster + forbids recall-from-memory; the parser
handles good + malformed JSON; apply_reasoned_flags sets flags + flag_source + is idempotent + leaves
unflagged rows untouched + does not mutate input; name resolution exact/fuzzy/drops-invented. No
network in any test.
"""

from __future__ import annotations

import pytest
from scorito_data.errors import LLMError
from scorito_data.setpiece_reasoning import (
    FLAG_SOURCE,
    ReasonedFlag,
    apply_reasoned_flags,
    build_reasoning_prompt,
    build_team_dossier,
    match_reasoned_to_player,
    parse_reasoning_response,
    reason_team_threats,
)

# (player_id, display, position) tuples, as the runner groups them
ROSTER = [
    ("ARG_lionel_messi", "Lionel Messi", "ATT"),
    ("ARG_enzo_fernandez", "Enzo Fernández", "MID"),
    ("ARG_cristian_romero", "Cristian Romero", "DEF"),
    ("ARG_emiliano_martinez", "Emiliano Martínez", "GK"),
]

# metric rows keyed by player_id. Messi: TRUSTED with a strong penalty record. Enzo: TRUSTED with
# penalty + FK data. Romero: a FUZZY (sub-0.85) row -> must be DROPPED from the dossier numbers.
# Martínez: NO metric row at all -> "no club data".
METRICS = {
    "ARG_lionel_messi": {
        "understat_id": "1001",
        "source_club": "Inter Miami",
        "match_confidence": "1.0",
        "pk": "5", "pkatt": "6", "pen_goals": "5", "fk_goals": "2",
        "setpiece_goals": "3", "gls": "20", "min": "2500",
    },
    "ARG_enzo_fernandez": {
        "understat_id": "1002",
        "source_club": "Chelsea",
        "match_confidence": "1.0",
        "pk": "2", "pkatt": "2", "pen_goals": "2", "fk_goals": "1",
        "setpiece_goals": "0", "gls": "10", "min": "3149",
    },
    # FUZZY join below the 0.85 trust gate -> DROPPED (listed as "no club data")
    "ARG_cristian_romero": {
        "understat_id": "1003",
        "source_club": "Tottenham",
        "match_confidence": "0.74",
        "pk": "0", "pkatt": "0", "pen_goals": "0", "fk_goals": "0",
        "setpiece_goals": "4", "gls": "4", "min": "1878",
    },
}


def _rows_from_roster(roster=ROSTER, iso3: str = "ARG") -> list[dict[str, str]]:
    return [
        {
            "player_id": pid,
            "display": display,
            "team_iso3": iso3,
            "position": pos,
            "position_source": "verified",
            "is_penalty_taker": "false",
            "is_set_piece_taker": "false",
        }
        for pid, display, pos in roster
    ]


class _FakeClient:
    """Stand-in for LLMClient: returns a canned parsed JSON object; records the messages it saw."""

    def __init__(self, response: dict[str, object]) -> None:
        self.response = response
        self.seen_messages: list[dict[str, str]] | None = None

    def chat_json(self, messages, *, json_mode: bool = True, temperature: float = 0.0):  # noqa: ANN001
        self.seen_messages = messages
        return self.response


# ---- dossier assembly -------------------------------------------------------


def test_dossier_drops_sub_trust_rows_but_lists_all_players() -> None:
    dossier = build_team_dossier("ARG", "Argentina", ROSTER, METRICS)
    # all 4 players listed (roster constraint), order preserved
    assert [p.player_id for p in dossier.players] == [pid for pid, _d, _p in ROSTER]
    by_id = {p.player_id: p for p in dossier.players}
    # TRUSTED rows carry numbers
    assert by_id["ARG_lionel_messi"].has_data is True
    assert by_id["ARG_lionel_messi"].pen_goals == 5.0
    assert by_id["ARG_enzo_fernandez"].has_data is True
    # FUZZY (0.74) row DROPPED -> no data despite a metric row existing
    assert by_id["ARG_cristian_romero"].has_data is False
    assert by_id["ARG_cristian_romero"].pen_goals is None
    # no metric row at all -> no data
    assert by_id["ARG_emiliano_martinez"].has_data is False
    # exactly the two trusted players have data
    assert {p.player_id for p in dossier.players_with_data} == {
        "ARG_lionel_messi",
        "ARG_enzo_fernandez",
    }


def test_dossier_requires_understat_match_not_just_confidence() -> None:
    # a row with high confidence but NO understat_id is not a real match -> dropped
    metrics = {
        "ARG_lionel_messi": {
            "understat_id": "",
            "source_club": "",
            "match_confidence": "1.0",
            "pen_goals": "5",
        }
    }
    dossier = build_team_dossier("ARG", "Argentina", ROSTER[:1], metrics)
    assert dossier.players[0].has_data is False


def test_dossier_handles_nan_and_blank_cells() -> None:
    metrics = {
        "ARG_lionel_messi": {
            "understat_id": "1001",
            "source_club": "Inter Miami",
            "match_confidence": "1.0",
            "pen_goals": "",      # blank
            "pkatt": "nan",       # NaN string
            "fk_goals": float("nan"),  # actual NaN
            "gls": "20",
        }
    }
    dossier = build_team_dossier("ARG", "Argentina", ROSTER[:1], metrics)
    p = dossier.players[0]
    assert p.has_data is True
    assert p.pen_goals is None
    assert p.pkatt is None
    assert p.fk_goals is None
    assert p.gls == 20.0


# ---- prompt -----------------------------------------------------------------


def test_prompt_includes_measured_numbers_and_constrains_to_roster() -> None:
    dossier = build_team_dossier("ARG", "Argentina", ROSTER, METRICS)
    messages = build_reasoning_prompt(dossier)
    assert messages[0]["role"] == "system"
    system = messages[0]["content"]
    user = messages[1]["content"]
    # every roster name listed (constrains the model)
    for _pid, display, _pos in ROSTER:
        assert display in user
    # MEASURED numbers are in the prompt
    assert "pen_goals=5" in user  # Messi's measured penalty goals
    assert "direct_fk_goals=2" in user
    # players without trusted data are shown as "no club data" (Romero fuzzy + Martínez missing)
    assert "no club data" in user
    # the prompt forbids recall-from-memory and forbids guessing
    assert "ONLY from the measured numbers" in system or "ONLY from these" in system
    assert "outside knowledge or memory" in system
    assert "rather than guessing" in system
    # club-vs-national uncertainty instruction present
    assert "NOT ALWAYS" in system
    # player_id is never leaked
    assert "ARG_lionel_messi" not in user


def test_prompt_empty_roster_raises() -> None:
    from scorito_data.setpiece_reasoning import TeamDossier

    with pytest.raises(LLMError):
        build_reasoning_prompt(TeamDossier("XXX", "Nowhere", ()))


# ---- parser -----------------------------------------------------------------


def test_parse_good_json() -> None:
    obj = {
        "flags": [
            {"player": "Lionel Messi", "role": "penalty_primary", "confidence": 0.9,
             "rationale": "5 pen goals on 6 attempts"},
            {"player": "Enzo Fernández", "role": "fk_threat", "confidence": 0.6,
             "rationale": "1 direct FK goal"},
        ]
    }
    flags = parse_reasoning_response(obj)
    assert len(flags) == 2
    assert flags[0].player_display == "Lionel Messi"
    assert flags[0].role == "penalty_primary"
    assert flags[0].confidence == 0.9
    assert "5 pen goals" in flags[0].rationale


def test_parse_missing_flags_key_raises() -> None:
    with pytest.raises(LLMError, match="flags"):
        parse_reasoning_response({"foo": "bar"})


def test_parse_skips_malformed_entries_but_keeps_good_ones() -> None:
    obj = {
        "flags": [
            {"player": "Lionel Messi", "role": "penalty_primary", "confidence": 0.9},
            {"player": "Ghost", "role": "not_a_role", "confidence": 0.9},   # bad role -> skip
            {"role": "set_piece_goal_threat", "confidence": 0.9},           # no name -> skip
            {"player": "X", "role": "fk_threat", "confidence": "high"},     # bad conf -> skip
        ]
    }
    flags = parse_reasoning_response(obj)
    assert len(flags) == 1
    assert flags[0].player_display == "Lionel Messi"


def test_parse_clamps_confidence() -> None:
    obj = {"flags": [{"player": "A", "role": "set_piece_goal_threat", "confidence": 1.5}]}
    assert parse_reasoning_response(obj)[0].confidence == 1.0


def test_parse_accepts_reasoning_alias() -> None:
    obj = {"flags": [{"player": "A", "role": "fk_threat", "confidence": 0.7, "reasoning": "x"}]}
    assert parse_reasoning_response(obj)[0].rationale == "x"


def test_reason_team_threats_with_mock_client_no_network() -> None:
    dossier = build_team_dossier("ARG", "Argentina", ROSTER, METRICS)
    client = _FakeClient(
        {"flags": [{"player": "Lionel Messi", "role": "penalty_primary", "confidence": 0.9}]}
    )
    flags = reason_team_threats(dossier, client=client)  # type: ignore[arg-type]
    assert len(flags) == 1
    assert client.seen_messages is not None  # the prompt was built + passed through


def test_reason_team_threats_propagates_malformed_as_error() -> None:
    dossier = build_team_dossier("ARG", "Argentina", ROSTER, METRICS)
    client = _FakeClient({"garbage": True})
    with pytest.raises(LLMError):
        reason_team_threats(dossier, client=client)  # type: ignore[arg-type]


# ---- name resolution --------------------------------------------------------


def test_match_exact_accent_insensitive() -> None:
    f = ReasonedFlag("enzo fernandez", "penalty_primary", 0.9)  # no accent
    assert match_reasoned_to_player(f, ROSTER) == "ARG_enzo_fernandez"


def test_match_fuzzy_minor_misspelling() -> None:
    f = ReasonedFlag("Cristian Romeroo", "set_piece_goal_threat", 0.7)  # extra 'o'
    assert match_reasoned_to_player(f, ROSTER) == "ARG_cristian_romero"


def test_match_invented_name_drops() -> None:
    f = ReasonedFlag("Cristiano Ronaldo", "penalty_primary", 0.9)
    assert match_reasoned_to_player(f, ROSTER) is None


# ---- apply_reasoned_flags ---------------------------------------------------


def test_apply_sets_penalty_and_set_piece_with_provenance() -> None:
    rows = _rows_from_roster()
    flags = {
        "ARG_lionel_messi": [ReasonedFlag("Lionel Messi", "penalty_primary", 0.9, "5/6 pens")],
        "ARG_enzo_fernandez": [ReasonedFlag("Enzo Fernández", "fk_threat", 0.7, "1 FK goal")],
    }
    updated, review = apply_reasoned_flags(rows, flags, metrics=METRICS, min_confidence=0.6)
    by_id = {r["player_id"]: r for r in updated}
    assert by_id["ARG_lionel_messi"]["is_penalty_taker"] == "true"
    assert by_id["ARG_lionel_messi"]["is_set_piece_taker"] == "false"
    assert by_id["ARG_lionel_messi"]["flag_source"] == FLAG_SOURCE
    # fk_threat maps to is_set_piece_taker
    assert by_id["ARG_enzo_fernandez"]["is_set_piece_taker"] == "true"
    assert by_id["ARG_enzo_fernandez"]["flag_source"] == FLAG_SOURCE
    assert len(review) == 2
    # review carries the cited measured numbers
    messi_rev = next(r for r in review if r.player_id == "ARG_lionel_messi")
    assert messi_rev.pen_goals == 5.0
    assert messi_rev.pkatt == 6.0
    assert messi_rev.rationale == "5/6 pens"


def test_apply_respects_min_confidence() -> None:
    rows = _rows_from_roster()
    flags = {"ARG_lionel_messi": [ReasonedFlag("Lionel Messi", "penalty_primary", 0.4)]}
    updated, review = apply_reasoned_flags(rows, flags, min_confidence=0.6)
    by_id = {r["player_id"]: r for r in updated}
    assert by_id["ARG_lionel_messi"]["is_penalty_taker"] == "false"
    assert by_id["ARG_lionel_messi"]["flag_source"] == ""
    assert review == []


def test_apply_secondary_only_flags_penalty_when_confident() -> None:
    rows = _rows_from_roster()
    low = {"ARG_enzo_fernandez": [ReasonedFlag("Enzo Fernández", "penalty_secondary", 0.65)]}
    updated, _ = apply_reasoned_flags(rows, low, min_confidence=0.6)
    by_id = {r["player_id"]: r for r in updated}
    assert by_id["ARG_enzo_fernandez"]["is_penalty_taker"] == "false"

    high = {"ARG_enzo_fernandez": [ReasonedFlag("Enzo Fernández", "penalty_secondary", 0.9)]}
    updated2, _ = apply_reasoned_flags(rows, high, min_confidence=0.6)
    by_id2 = {r["player_id"]: r for r in updated2}
    assert by_id2["ARG_enzo_fernandez"]["is_penalty_taker"] == "true"


def test_apply_leaves_unflagged_rows_untouched() -> None:
    rows = _rows_from_roster()
    flags = {"ARG_lionel_messi": [ReasonedFlag("Lionel Messi", "penalty_primary", 0.9)]}
    updated, _ = apply_reasoned_flags(rows, flags, min_confidence=0.6)
    by_id = {r["player_id"]: r for r in updated}
    gk = by_id["ARG_emiliano_martinez"]
    assert gk["is_penalty_taker"] == "false"
    assert gk["is_set_piece_taker"] == "false"
    assert gk["flag_source"] == ""
    # position never changed
    assert gk["position"] == "GK"
    assert gk["position_source"] == "verified"


def test_apply_does_not_mutate_input_rows() -> None:
    rows = _rows_from_roster()
    flags = {"ARG_lionel_messi": [ReasonedFlag("Lionel Messi", "penalty_primary", 0.9)]}
    apply_reasoned_flags(rows, flags)
    assert "flag_source" not in rows[0]
    assert rows[0]["is_penalty_taker"] == "false"


def test_apply_is_idempotent() -> None:
    rows = _rows_from_roster()
    flags = {
        "ARG_lionel_messi": [ReasonedFlag("Lionel Messi", "penalty_primary", 0.9)],
        "ARG_enzo_fernandez": [ReasonedFlag("Enzo Fernández", "set_piece_goal_threat", 0.7)],
    }
    once, _ = apply_reasoned_flags(rows, flags, min_confidence=0.6)
    twice, _ = apply_reasoned_flags(once, flags, min_confidence=0.6)
    assert once == twice


def test_empty_flags_flags_nobody() -> None:
    rows = _rows_from_roster()
    dossier = build_team_dossier("ARG", "Argentina", ROSTER, METRICS)
    client = _FakeClient({"flags": []})  # model returned "unsure -> empty"
    flags = reason_team_threats(dossier, client=client)  # type: ignore[arg-type]
    assert flags == []
    updated, review = apply_reasoned_flags(rows, {})
    assert review == []
    assert all(r["is_penalty_taker"] == "false" for r in updated)
    assert all(r["flag_source"] == "" for r in updated)


def test_end_to_end_resolution_into_apply() -> None:
    """Mocked LLM -> resolve names -> apply, the runner's pipeline, fully offline."""
    rows = _rows_from_roster()
    dossier = build_team_dossier("ARG", "Argentina", ROSTER, METRICS)
    client = _FakeClient(
        {
            "flags": [
                {"player": "Lionel Messi", "role": "penalty_primary", "confidence": 0.9},
                {"player": "Enzo Fernandez", "role": "fk_threat", "confidence": 0.7},  # accent-folded
                {"player": "Kylian Mbappé", "role": "fk_threat", "confidence": 0.9},  # invented -> drop
            ]
        }
    )
    reasoned = reason_team_threats(dossier, client=client)  # type: ignore[arg-type]
    by_player: dict[str, list[ReasonedFlag]] = {}
    for flag in reasoned:
        pid = match_reasoned_to_player(flag, ROSTER)
        if pid:
            by_player.setdefault(pid, []).append(flag)
    assert set(by_player) == {"ARG_lionel_messi", "ARG_enzo_fernandez"}
    updated, review = apply_reasoned_flags(rows, by_player, metrics=METRICS, min_confidence=0.6)
    by_id = {r["player_id"]: r for r in updated}
    assert by_id["ARG_lionel_messi"]["is_penalty_taker"] == "true"
    assert by_id["ARG_enzo_fernandez"]["is_set_piece_taker"] == "true"
    assert len(review) == 2
