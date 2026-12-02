"""DataBundle assembler: FixtureDraw + OddsSnapshots + Players from the cache (ADR-0006).

build_bundle() is the convenience container the orchestrator passes downstream. It is cache-first:
with NETWORK_DISABLED set and the fixtures populated, it stays fully offline + deterministic.
History is included for WP2's fallback / WP7 backtest; odds are optional (want_odds).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime

from scorito_contracts import FixtureDraw, MarketKey, OddsSnapshot, Player, Region

from .cache import ParquetCache
from .dependencies import get_logger
from .martj42 import HistoryFrames, load_fixture_draw, load_history
from .odds import OddsBudget, fetch_odds
from .squads import load_squads

log = get_logger(__name__)


@dataclass(frozen=True)
class DataBundle:
    fixtures: FixtureDraw
    odds: list[OddsSnapshot] = field(default_factory=list)
    players: list[Player] = field(default_factory=list)
    history: HistoryFrames | None = None


async def build_bundle(
    *,
    as_of: date | None = None,
    want_odds: bool = True,
    want_players: bool = True,
    want_history: bool = False,
    markets: list[MarketKey] | None = None,
    regions: list[Region] | None = None,
    budget: OddsBudget | None = None,
    cache: ParquetCache | None = None,
) -> DataBundle:
    """Assemble a DataBundle. Each loader is cache-first; odds are write-once and budget-guarded."""
    as_of = as_of or datetime.now(UTC).date()
    cache = cache or ParquetCache()

    fixtures = await load_fixture_draw(as_of=as_of, cache=cache)

    odds: list[OddsSnapshot] = []
    if want_odds:
        odds = await fetch_odds(
            markets=markets or [MarketKey.H2H, MarketKey.TOTALS],
            regions=regions or [Region.EU],
            as_of=as_of,
            budget=budget or OddsBudget(),
            cache=cache,
        )

    players: list[Player] = []
    if want_players:
        players = await load_squads(as_of=as_of, cache=cache)

    history: HistoryFrames | None = None
    if want_history:
        history = await load_history(as_of=as_of, cache=cache)

    log.info(
        "service.bundle",
        matches=len(fixtures.matches),
        groups=len(fixtures.groups),
        odds=len(odds),
        players=len(players),
        history=bool(history),
    )
    return DataBundle(fixtures=fixtures, odds=odds, players=players, history=history)
