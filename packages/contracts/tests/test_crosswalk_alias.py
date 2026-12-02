"""resolve_team tolerates the '&' vs 'and' spelling gap; OddsSnapshot carries optional event meta."""

from __future__ import annotations

from datetime import UTC, datetime

from scorito_contracts import OddsSnapshot, resolve_team


def test_ampersand_alias_resolves() -> None:
    # The Odds API spells it "Bosnia & Herzegovina"; the crosswalk has "Bosnia and Herzegovina".
    assert resolve_team("Bosnia & Herzegovina").iso3 == resolve_team("Bosnia and Herzegovina").iso3


def test_oddssnapshot_event_meta_optional() -> None:
    bare = OddsSnapshot(match_id="m", pulled_at_utc=datetime.now(UTC), region="eu", quotes=())
    assert bare.home_team is None and bare.away_team is None and bare.commence_time is None

    ko = OddsSnapshot(
        match_id="e1", pulled_at_utc=datetime.now(UTC), region="eu", quotes=(),
        home_team="USA", away_team="Bosnia & Herzegovina", commence_time=datetime(2026, 7, 2, tzinfo=UTC),
    )
    assert ko.home_team == "USA"
    assert ko.away_team == "Bosnia & Herzegovina"
    assert ko.commence_time is not None
