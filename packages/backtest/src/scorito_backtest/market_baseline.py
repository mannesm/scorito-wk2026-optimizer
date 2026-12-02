"""Build the de-vigged MARKET baseline for the backtest from REAL historical odds (Build A).

This is the ONLY backtest module besides :mod:`scorito_backtest.datasets` that touches the network,
and it does so lazily (``scorito_data.odds`` is imported inside the function) so the fast offline unit
suite never reaches for credits. Every historical snapshot is cached WRITE-ONCE (credit protection); a
re-run replays at zero credits.

WHAT IT PRODUCES
    A ``{match_id: (p_home, p_draw, p_away)}`` map of de-vigged 1X2 probabilities, oriented to each
    :class:`MatchRecord`'s OWN home/away, suitable as ``Dataset.market_probs`` for the paired
    model-vs-market RPS comparison in :func:`scorito_backtest.walkforward.evaluate`.

PRE-KICKOFF / NO-LEAKAGE (the LOCKED requirement — WP7 §4)
    The vs-market baseline MUST be built from odds STRICTLY before each match's kickoff; an at/after-
    kickoff snapshot prices a settled (or in-play) result and would leak the outcome into the very
    number this package exists to produce honestly. The Odds API ``/v4/historical`` returns the nearest
    snapshot ≤ the requested ``date`` (5-min snapshots), so a naive "fixed evening hour" snapshot is
    POST-RESULT for every match that day. We therefore use the TRUE per-match closing line:

      1. DISCOVERY pass — one snapshot per distinct match date at ``<date>T06:00:00Z`` (06:00Z is
         strictly before every WC2022/EURO kickoff, which are ≥ ~10:00Z). This pass is used ONLY to
         read each event's ``commence_time`` (kickoff) + its team labels; the discovery instant is
         itself asserted to precede the documented earliest-kickoff bound.
      2. CLOSING pass — for each resolved record, take a per-match snapshot at
         ``commence_time − lead_minutes`` (the closing line, ~``lead_minutes`` before kickoff). Snapshots
         that resolve to the SAME instant (simultaneous final-round matches) are fetched ONCE (the
         write-once cache also de-dups credits). Before fetching we ASSERT ``snapshot_instant <
         commence_time`` and raise :class:`MarketLeakageError` otherwise — the leakage tripwire.

    ``lead_minutes`` (default 120) and ``discovery_hour_utc`` (default 6) are parameters so the instant
    can be tuned. TODO(ADR-0015): the per-match closing line implemented here is the intended baseline;
    a sharp/exchange-consensus + line-movement construction is the further upgrade tracked there.

ORIENTATION CORRECTNESS (the load-bearing invariant)
    The bookmaker labels its 1X2 outcomes with the EVENT's home/away spelling, which may differ from
    the martj42 record spelling AND may list the teams in the opposite home/away order. We therefore:
      1. de-vig using the EVENT's OWN h2h labels (so :func:`devig` always matches the outcomes), then
      2. ORIENT the resulting (p_home, p_draw, p_away) to the RECORD's home/away — swapping p_home and
         p_away when the event's "home" label resolves to the record's AWAY team.
    A silent swap here would corrupt every RPS, so orientation is driven by resolved team IDENTITY
    (alias + exact + fuzzy match against the record names), never by event order or string position.
    Any record with no resolvable event is SKIPPED (logged), and coverage is reported honestly.
"""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING

import structlog
from scorito_contracts import MarketKey, OddsSnapshot, Region

from .errors import MarketLeakageError
from .walkforward import MatchRecord

if TYPE_CHECKING:
    from scorito_data.cache import ParquetCache
    from scorito_data.odds import OddsBudget

log = structlog.get_logger(__name__)

# Documented earliest-kickoff bound (UTC hour) for the supported past tournaments. WC2022 (Qatar) and
# the EUROs never kick off before ~10:00 UTC, so a 06:00Z discovery snapshot is PROVABLY pre-kickoff
# for every match. The discovery instant is asserted against this bound (defence-in-depth).
_EARLIEST_KICKOFF_HOUR_UTC = 10

# Local minimal team-name resolver. Mirrors orchestration.odds_join._ALIASES but is replicated here
# so the backtest package does not import orchestration. Keys are lower-cased bookmaker / event
# spellings; values are the OTHER canonical spelling we also accept. Resolution is symmetric (we
# match either spelling against the record names), so we list both directions where useful.
_ALIASES: dict[str, str] = {
    "usa": "united states",
    "united states of america": "united states",
    "united states": "usa",
    "south korea": "korea republic",
    "korea republic": "south korea",
    "ir iran": "iran",
    "iran": "ir iran",
    "cote d'ivoire": "ivory coast",
    "côte d'ivoire": "ivory coast",
    "ivory coast": "cote d'ivoire",
    "czechia": "czech republic",
    "czech republic": "czechia",
    "turkiye": "turkey",
    "türkiye": "turkey",
    "turkey": "turkiye",
    "bosnia & herzegovina": "bosnia and herzegovina",
    "bosnia and herzegovina": "bosnia & herzegovina",
}

_FUZZY_CUTOFF = 0.84

# Draw labels (so we can pull the two TEAM labels out of an h2h quote).
_DRAW_LABELS = {"draw", "x", "tie", "d"}


def _norm(s: str) -> str:
    return s.strip().lower()


def _candidate_spellings(label: str) -> list[str]:
    """All lower-cased spellings we will try for a bookmaker `label` (itself + its alias)."""
    low = _norm(label)
    out = [low]
    alias = _ALIASES.get(low)
    if alias and alias not in out:
        out.append(alias)
    return out


def _resolve_to_record_team(label: str, record_names: dict[str, str]) -> str | None:
    """Resolve a bookmaker team `label` to one of the record's team names.

    ``record_names`` maps lower-cased record team name -> the original-cased record name. We try, in
    order: alias/exact spellings, then a fuzzy match (``difflib`` cutoff 0.84) against the record
    names. Returns the original-cased record name, or None if unresolved.
    """
    # 1. alias + exact (also tries the alias of the label against the record spellings)
    for spelling in _candidate_spellings(label):
        if spelling in record_names:
            return record_names[spelling]
    # 2. fuzzy fallback against the record names (compare on the lower-cased label)
    hit = difflib.get_close_matches(_norm(label), list(record_names), n=1, cutoff=_FUZZY_CUTOFF)
    return record_names[hit[0]] if hit else None


def _h2h_team_labels(snapshot: OddsSnapshot) -> tuple[str, str] | None:
    """The two TEAM labels (non-draw) from a 3-way h2h quote, or None if absent/degenerate."""
    for q in snapshot.quotes:
        if q.market not in (MarketKey.H2H.value, MarketKey.H2H_3WAY.value):
            continue
        teams = [lbl for lbl in q.outcomes if _norm(lbl) not in _DRAW_LABELS]
        if len(teams) == 2:
            return teams[0], teams[1]
    return None


def _parse_iso(ts: str) -> datetime:
    """Parse an ISO8601 UTC timestamp (accepts a trailing ``Z``) into an aware datetime."""
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _closing_snapshot_iso(commence_iso: str, lead_minutes: int) -> tuple[str, datetime, datetime]:
    """The closing-line snapshot instant ``commence − lead_minutes``.

    Returns ``(snapshot_iso, snapshot_dt, commence_dt)``. The snapshot_iso is normalized to a ``Z``
    suffix (UTC) so identical instants produce an identical cache key (credit de-dup). The caller
    asserts ``snapshot_dt < commence_dt`` via :func:`_assert_pre_kickoff` before any fetch.
    """
    commence_dt = _parse_iso(commence_iso)
    snapshot_dt = commence_dt - timedelta(minutes=lead_minutes)
    snapshot_iso = snapshot_dt.astimezone(tz=commence_dt.tzinfo).strftime("%Y-%m-%dT%H:%M:%SZ")
    return snapshot_iso, snapshot_dt, commence_dt


def _assert_pre_kickoff(snapshot_dt: datetime, commence_dt: datetime, *, detail: str = "") -> None:
    """Leakage tripwire: raise :class:`MarketLeakageError` unless snapshot is STRICTLY before kickoff."""
    if not (snapshot_dt < commence_dt):
        raise MarketLeakageError(snapshot_dt.isoformat(), commence_dt.isoformat(), detail=detail)


def _find_event_for_record(
    rec: MatchRecord, events_with_labels: Sequence[tuple[tuple[str, str], OddsSnapshot]]
) -> tuple[OddsSnapshot, str, str] | None:
    """Resolve ``rec`` to the event whose two h2h team labels resolve to the record's two teams.

    Returns ``(snapshot, lbl_a, lbl_b)`` (the bookmaker's own home/away labels) or None if no event in
    the supplied list resolves to the record's unordered team pair.
    """
    home = rec.match.home.martj42_name
    away = rec.match.away.martj42_name
    record_names = {_norm(home): home, _norm(away): away}
    for (lbl_a, lbl_b), snap in events_with_labels:
        ra = _resolve_to_record_team(lbl_a, record_names)
        rb = _resolve_to_record_team(lbl_b, record_names)
        if ra is not None and rb is not None and {ra, rb} == {home, away}:
            return snap, lbl_a, lbl_b
    return None


def _index_events(snapshots: Sequence[OddsSnapshot]) -> list[tuple[tuple[str, str], OddsSnapshot]]:
    """Index snapshots that carry a usable 3-way h2h book by their two team labels."""
    indexed: list[tuple[tuple[str, str], OddsSnapshot]] = []
    for snap in snapshots:
        labels = _h2h_team_labels(snap)
        if labels is not None:
            indexed.append((labels, snap))
    return indexed


def market_probs_for_records(
    records: Sequence[MatchRecord],
    *,
    sport_key: str,
    markets: tuple[MarketKey, ...] = (MarketKey.H2H, MarketKey.TOTALS),
    region: Region = Region.EU,
    budget: OddsBudget,
    cache: ParquetCache | None = None,
    lead_minutes: int = 120,
    discovery_hour_utc: int = 6,
) -> dict[str, tuple[float, float, float]]:
    """De-vigged 1X2 market probabilities per match from the TRUE pre-kickoff closing line.

    Two passes (see the module docstring for the full no-leakage rationale):
      1. DISCOVERY — one snapshot per distinct match date at ``<date>T{discovery_hour_utc}:00:00Z`` to
         read each event's ``commence_time`` (kickoff). The discovery hour is asserted strictly before
         the earliest-kickoff bound so the read itself is leakage-free.
      2. CLOSING — for each resolved record, a per-match snapshot at ``commence_time − lead_minutes``;
         ``snapshot_instant < commence_time`` is asserted (raises :class:`MarketLeakageError`) BEFORE
         fetching. Records sharing an instant are fetched once (write-once cache de-dups credits).

    Every snapshot is cache-first + write-once (re-runs spend zero credits). Records with no resolvable
    event (or a degenerate book) are SKIPPED and coverage is logged honestly. Returns
    ``{match_id: (pH, pD, pA)}`` oriented to each record's home/away, for resolved matches only.
    """
    if discovery_hour_utc >= _EARLIEST_KICKOFF_HOUR_UTC:
        # Defence-in-depth: the discovery snapshot is only valid (leakage-free) if it precedes the
        # earliest possible kickoff. 06:00Z default is safe; refuse a misconfigured late hour.
        raise MarketLeakageError(
            f"{discovery_hour_utc:02d}:00:00Z",
            f"{_EARLIEST_KICKOFF_HOUR_UTC:02d}:00:00Z",
            detail=(
                f"discovery_hour_utc={discovery_hour_utc} is not before the earliest-kickoff bound "
                f"{_EARLIEST_KICKOFF_HOUR_UTC}:00Z; pick an earlier discovery hour."
            ),
        )

    # Lazy imports: the fast offline suite must never pull scorito_data / penaltyblog.
    import asyncio

    from scorito_data.odds import fetch_historical_snapshot
    from scorito_match_model.devig import DevigError, devig

    # group records by their match date so we fetch one DISCOVERY snapshot per date
    by_date: dict[date, list[MatchRecord]] = {}
    for rec in records:
        by_date.setdefault(rec.match_date, []).append(rec)

    out: dict[str, tuple[float, float, float]] = {}
    n_records = len(records)
    n_resolved = 0
    n_unresolved = 0

    async def _run() -> None:
        nonlocal n_resolved, n_unresolved

        # ---- PASS 1: discovery — read commence_time per resolvable record (leakage-free read) ----
        # closing_targets: snapshot_iso -> list of (record, lbl_a, lbl_b) needing that instant.
        closing_targets: dict[str, list[tuple[MatchRecord, str, str]]] = {}
        for d in sorted(by_date):
            discovery_iso = f"{d.isoformat()}T{discovery_hour_utc:02d}:00:00Z"
            disc = await fetch_historical_snapshot(
                sport_key=sport_key,
                snapshot_iso=discovery_iso,
                markets=list(markets),
                regions=[region],
                budget=budget,
                cache=cache,
            )
            indexed = _index_events(disc.snapshots)
            for rec in by_date[d]:
                matched = _find_event_for_record(rec, indexed)
                if matched is None:
                    n_unresolved += 1
                    log.info(
                        "market_baseline.unresolved",
                        match_id=rec.match.match_id,
                        home=rec.match.home.martj42_name,
                        away=rec.match.away.martj42_name,
                        date=str(d),
                    )
                    continue
                event_snap, lbl_a, lbl_b = matched
                commence_iso = disc.commence_times.get(event_snap.match_id)
                if not commence_iso:
                    n_unresolved += 1
                    log.info(
                        "market_baseline.no_commence_time",
                        match_id=rec.match.match_id,
                        event_id=event_snap.match_id,
                    )
                    continue
                snapshot_iso, snapshot_dt, commence_dt = _closing_snapshot_iso(
                    commence_iso, lead_minutes
                )
                # LEAKAGE TRIPWIRE: the closing snapshot MUST be strictly before kickoff.
                _assert_pre_kickoff(
                    snapshot_dt,
                    commence_dt,
                    detail=f"match_id={rec.match.match_id} event_id={event_snap.match_id}",
                )
                closing_targets.setdefault(snapshot_iso, []).append((rec, lbl_a, lbl_b))

        # ---- PASS 2: closing — one fetch per unique instant; de-vig + orient ----
        for snapshot_iso in sorted(closing_targets):
            closing = await fetch_historical_snapshot(
                sport_key=sport_key,
                snapshot_iso=snapshot_iso,
                markets=list(markets),
                regions=[region],
                budget=budget,
                cache=cache,
            )
            indexed = _index_events(closing.snapshots)
            for rec, _disc_lbl_a, _disc_lbl_b in closing_targets[snapshot_iso]:
                # re-resolve within the CLOSING snapshot (its labels are authoritative for this fetch)
                matched = _find_event_for_record(rec, indexed)
                if matched is None:
                    n_unresolved += 1
                    log.info(
                        "market_baseline.unresolved_at_close",
                        match_id=rec.match.match_id,
                        snapshot=snapshot_iso,
                    )
                    continue
                event_snap, lbl_a, lbl_b = matched
                try:
                    # de-vig using the EVENT's OWN h2h labels so devig always matches the outcomes:
                    # (p_a, p_draw, p_b) is oriented to lbl_a as "home".
                    res = devig(event_snap, home_team=lbl_a, away_team=lbl_b)
                except DevigError as exc:
                    n_unresolved += 1
                    log.info(
                        "market_baseline.devig_failed",
                        match_id=rec.match.match_id,
                        reason=str(exc),
                    )
                    continue

                # ORIENT to the record's home/away (correctness-critical). lbl_a was passed as devig's
                # home_team, so res.p_home is P(lbl_a wins). If lbl_a is actually the record's AWAY
                # team, swap home<->away.
                home = rec.match.home.martj42_name
                record_names = {
                    _norm(home): home,
                    _norm(rec.match.away.martj42_name): rec.match.away.martj42_name,
                }
                if _resolve_to_record_team(lbl_a, record_names) == home:
                    triple = (res.p_home, res.p_draw, res.p_away)
                else:
                    triple = (res.p_away, res.p_draw, res.p_home)

                out[rec.match.match_id] = triple
                n_resolved += 1

    asyncio.run(_run())

    log.info(
        "market_baseline.coverage",
        sport_key=sport_key,
        n_records=n_records,
        n_resolved=n_resolved,
        n_unresolved=n_unresolved,
        coverage=(n_resolved / n_records if n_records else 0.0),
        lead_minutes=lead_minutes,
        discovery_hour_utc=discovery_hour_utc,
    )
    return out
