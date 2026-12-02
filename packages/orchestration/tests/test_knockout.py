"""build_knockout_entry integration — hermetic (fetch + squads monkeypatched).

Proves the knockout glue end-to-end on a FINAL (1-match) bracket: bracket from the odds events,
after-ET grids, champion=None, one scoreline per fixture, rules-required topscorer count, the
out-list exclude, and the per-round completeness guard.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
import scorito_orchestration.knockout as ko
from scorito_contracts import OddsQuote, OddsSnapshot, Phase, Player, Position, Region, TeamRef

SCORER = "player_goal_scorer_anytime"


def _bulk(eid: str, home: str, away: str) -> OddsSnapshot:
    return OddsSnapshot(
        match_id=eid, pulled_at_utc=datetime(2026, 6, 28, tzinfo=UTC), region="eu",
        quotes=(
            OddsQuote(
                market="h2h", bookmaker="pinnacle", outcomes={home: 1.8, "Draw": 3.6, away: 4.0}
            ),
            OddsQuote(
                market="totals", bookmaker="pinnacle", point=2.5,
                outcomes={"Over": 1.9, "Under": 1.95},
            ),
        ),
        home_team=home, away_team=away, commence_time=datetime(2026, 7, 19, 19, 0, tzinfo=UTC),
    )


def _scorer(eid: str, names: list[str]) -> OddsSnapshot:
    return OddsSnapshot(
        match_id=eid, pulled_at_utc=datetime(2026, 6, 28, tzinfo=UTC), region="eu",
        quotes=(
            OddsQuote(
                market=SCORER, bookmaker="pinnacle",
                outcomes={**{n: 2.5 for n in names}, "Other": 4.0},
            ),
        ),
    )


def _fake_players() -> list[Player]:
    out: list[Player] = []
    for iso, disp in (("ESP", "Spain"), ("FRA", "France")):
        tref = TeamRef(iso3=iso, display=disp, martj42_name=disp)
        for i in range(3):  # 3 per finalist -> the out-list test can drop one and still fill 4
            out.append(Player(player_id=f"{iso}_{i}", display=f"{iso} Striker {i}", team=tref,
                              position=Position.ATT, position_source="verified"))
    return out


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch) -> None:
    bulk = [_bulk("f1", "Spain", "France")]
    scorer = {
        "f1": _scorer("f1", [f"ESP Striker {i}" for i in range(3)] + [f"FRA Striker {i}" for i in range(3)]),
    }

    async def fake_fetch_odds(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        return bulk

    async def fake_fetch_scorer(event_ids, **_k):  # noqa: ANN001, ANN003, ANN202
        return [scorer[eid] for eid in event_ids]

    monkeypatch.setattr(ko, "fetch_odds", fake_fetch_odds)
    monkeypatch.setattr(ko, "fetch_scorer_odds", fake_fetch_scorer)
    monkeypatch.setattr(ko, "load_players", _fake_players)


def test_build_knockout_entry_shape(patched: None) -> None:
    r = ko.build_knockout_entry(Phase.FINAL, regions=(Region.EU,))
    e = r.entry
    assert e.phase is Phase.FINAL
    assert e.champion is None  # locked at group, carried forward
    assert len(e.scorelines) == 1  # one per fixture (FINAL = 1)
    assert len(e.topscorers) == 4  # rules.topscorer_count(FINAL)
    assert r.odds_coverage == 1  # the grid is a market grid
    assert all("after_extra_time" in g.provenance for g in r.grids)
    assert e.entry_hash.startswith("sha256:")
    # champion EV is NOT re-added in a knockout round.
    assert e.expected_total_points == pytest.approx(
        sum(s.expected_points for s in e.scorelines) + sum(t.expected_points for t in e.topscorers)
    )


def test_build_knockout_entry_out_list(patched: None) -> None:
    full = ko.build_knockout_entry(Phase.FINAL, regions=(Region.EU,))
    dropped = {full.entry.topscorers[0].player.player_id}
    trimmed = ko.build_knockout_entry(
        Phase.FINAL, regions=(Region.EU,), exclude_player_ids=tuple(dropped)
    )
    assert len(trimmed.entry.topscorers) == 4
    assert dropped.isdisjoint({t.player.player_id for t in trimmed.entry.topscorers})


def test_build_knockout_entry_rejects_group(patched: None) -> None:
    with pytest.raises(ko.PipelineError):
        ko.build_knockout_entry(Phase.GROUP, regions=(Region.EU,))


def test_completeness_guard_rejects_wrong_count(patched: None) -> None:
    # The feed posts 1 event; R32 expects 16 -> the per-round guard must refuse (not silently build 1).
    with pytest.raises(ko.PipelineError, match="expected 16"):
        ko.build_knockout_entry(Phase.R32, regions=(Region.EU,))
