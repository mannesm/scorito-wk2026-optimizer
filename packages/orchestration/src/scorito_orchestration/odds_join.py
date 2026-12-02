"""Join Odds API snapshots to fixture matches and canonicalize their labels.

WP1 emits ``OddsSnapshot``s keyed by the Odds API *event id*, with 1X2 outcome labels spelled the
bookmaker's way (which may differ from our crosswalk display names). The fixture matches are keyed by
``G_<group>_<n>`` with our canonical ``TeamRef``s. This module resolves each snapshot to its fixture
match (by unordered team pair, with fuzzy fallback) and RE-LABELS the 1X2 outcomes to the match's
canonical home/away display names + "Draw", re-keying the snapshot to the fixture ``match_id``.

After this, ``MatchModelService.grid(match, snapshot)`` works directly: de-vig matches the home/away
labels by name, so grid orientation follows the fixture regardless of the bookmaker's home/away choice.
"""

from __future__ import annotations

import difflib

import structlog
from scorito_contracts import (
    FixtureDraw,
    MarketKey,
    Match,
    OddsQuote,
    OddsSnapshot,
)

from .errors import OddsJoinError

log = structlog.get_logger(__name__)

_DRAW_LABELS = {"draw", "x", "tie"}

# Known bookmaker spellings -> our canonical display (extend as the join surfaces misses).
_ALIASES: dict[str, str] = {
    "usa": "United States",
    "united states of america": "United States",
    "south korea": "Korea Republic",
    "korea republic": "Korea Republic",
    "ir iran": "Iran",
    "cote d'ivoire": "Ivory Coast",
    "côte d'ivoire": "Ivory Coast",
    "czechia": "Czech Republic",
    "turkiye": "Turkey",
    "türkiye": "Turkey",
}


def _is_draw(label: str) -> bool:
    return label.strip().lower() in _DRAW_LABELS


def _h2h_quote(snapshot: OddsSnapshot) -> OddsQuote | None:
    cands = [
        q
        for q in snapshot.quotes
        if q.market in (MarketKey.H2H.value, MarketKey.H2H_3WAY.value) and len(q.outcomes) >= 3
    ]
    return cands[0] if cands else None


def _team_labels(quote: OddsQuote) -> list[str]:
    return [lbl for lbl in quote.outcomes if not _is_draw(lbl)]


def _resolve_label(label: str, display_pool: list[str]) -> str | None:
    """Return a canonical name (present in display_pool) for a bookmaker team `label`, or None."""
    low = label.strip().lower()
    pool_lower = {d.strip().lower(): d for d in display_pool}
    # alias first (maps a known bookmaker spelling to our canonical display)
    if low in _ALIASES and _ALIASES[low].strip().lower() in pool_lower:
        return pool_lower[_ALIASES[low].strip().lower()]
    # exact match against any fixture team display / martj42 name / iso3
    if low in pool_lower:
        return pool_lower[low]
    # fuzzy fallback
    hit = difflib.get_close_matches(label, display_pool, n=1, cutoff=0.84)
    return hit[0] if hit else None


def join_odds_to_fixtures(
    fixtures: FixtureDraw, snapshots: list[OddsSnapshot]
) -> dict[str, OddsSnapshot]:
    """Map fixture match_id -> a canonicalized OddsSnapshot (1X2 labels = home/away display + Draw).

    Matches with no resolvable snapshot are simply absent (the pipeline falls back to the history grid).
    Raises OddsJoinError only on an internally inconsistent snapshot (a 1X2 book whose two teams can't
    both be resolved to the SAME fixture match), which would otherwise corrupt a grid silently.
    """
    # index fixture matches by frozenset of the two iso3s
    by_pair: dict[frozenset[str], Match] = {}
    display_to_team: dict[str, str] = {}  # display/martj42 name -> iso3
    display_pool: list[str] = []
    for m in fixtures.matches:
        by_pair[frozenset({m.home.iso3, m.away.iso3})] = m
        for ref in (m.home, m.away):
            for name in (ref.display, ref.martj42_name, ref.iso3):
                if name and name not in display_to_team:
                    display_to_team[name] = ref.iso3
                    display_pool.append(name)

    out: dict[str, OddsSnapshot] = {}
    joined = unresolved = 0
    for snap in snapshots:
        q = _h2h_quote(snap)
        if q is None:
            unresolved += 1
            continue
        labels = _team_labels(q)
        if len(labels) != 2:
            unresolved += 1
            continue
        disp_a = _resolve_label(labels[0], display_pool)
        disp_b = _resolve_label(labels[1], display_pool)
        if disp_a is None or disp_b is None:
            log.info("odds_join.unresolved_team", labels=labels, event_id=snap.match_id)
            unresolved += 1
            continue
        iso_a, iso_b = display_to_team[disp_a], display_to_team[disp_b]
        match = by_pair.get(frozenset({iso_a, iso_b}))
        if match is None:
            log.info("odds_join.no_fixture", a=disp_a, b=disp_b, event_id=snap.match_id)
            unresolved += 1
            continue
        if iso_a == iso_b:
            raise OddsJoinError(f"Snapshot {snap.match_id} resolved both teams to {iso_a}.")
        out[match.match_id] = _relabel(snap, match, {labels[0]: iso_a, labels[1]: iso_b})
        joined += 1

    log.info("odds_join", joined=joined, unresolved=unresolved, fixtures=len(fixtures.matches))
    return out


def event_to_match(fixtures: FixtureDraw, snapshots: list[OddsSnapshot]) -> dict[str, Match]:
    """Map Odds API event id -> fixture Match, by resolving each snapshot's 1X2 team labels.

    Used to attach event-level player-scorer snapshots (which carry NO team labels of their own) to a
    fixture match via the h2h snapshot for the same event id.
    """
    by_pair: dict[frozenset[str], Match] = {}
    display_to_team: dict[str, str] = {}
    display_pool: list[str] = []
    for m in fixtures.matches:
        by_pair[frozenset({m.home.iso3, m.away.iso3})] = m
        for ref in (m.home, m.away):
            for name in (ref.display, ref.martj42_name, ref.iso3):
                if name and name not in display_to_team:
                    display_to_team[name] = ref.iso3
                    display_pool.append(name)

    out: dict[str, Match] = {}
    for snap in snapshots:
        q = _h2h_quote(snap)
        if q is None:
            continue
        labels = _team_labels(q)
        if len(labels) != 2:
            continue
        da, db = _resolve_label(labels[0], display_pool), _resolve_label(labels[1], display_pool)
        if da is None or db is None:
            continue
        m = by_pair.get(frozenset({display_to_team[da], display_to_team[db]}))
        if m is not None:
            out[snap.match_id] = m
    return out


def _relabel(snap: OddsSnapshot, match: Match, label_to_iso: dict[str, str]) -> OddsSnapshot:
    """Re-key to the fixture match_id and rename 1X2 outcomes to canonical home/away BY ISO3 IDENTITY.

    Orientation comes from the iso3 already resolved in the join — never from fuzzy string similarity
    or bookmaker event order (which could silently transpose the grid). Raises if a label's iso3 is
    not one of the match's two teams.
    """
    iso_to_disp = {match.home.iso3: match.home.display, match.away.iso3: match.away.display}
    label_to_canon: dict[str, str] = {}
    for lbl, iso in label_to_iso.items():
        disp = iso_to_disp.get(iso)
        if disp is None:
            raise OddsJoinError(
                f"Snapshot {snap.match_id}: label {lbl!r} -> iso {iso} is not in match "
                f"{match.match_id} ({match.home.iso3}/{match.away.iso3})."
            )
        label_to_canon[lbl] = disp
    if len(set(label_to_canon.values())) < 2:
        raise OddsJoinError(
            f"Snapshot {snap.match_id}: both 1X2 labels resolved to the same side for "
            f"{match.match_id} (would transpose the grid)."
        )

    new_quotes: list[OddsQuote] = []
    for q in snap.quotes:
        if q.market in (MarketKey.H2H.value, MarketKey.H2H_3WAY.value):
            renamed = {}
            for lbl, price in q.outcomes.items():
                if _is_draw(lbl):
                    renamed["Draw"] = price
                else:
                    renamed[label_to_canon.get(lbl, lbl)] = price
            new_quotes.append(q.model_copy(update={"outcomes": renamed}))
        else:
            new_quotes.append(q)
    return snap.model_copy(update={"match_id": match.match_id, "quotes": tuple(new_quotes)})
