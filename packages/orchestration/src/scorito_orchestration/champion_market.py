"""Market-anchor the CHAMPION to the de-vigged tournament-winner (outright) futures.

ADR-0003: the market is primary, so the de-vigged outright market IS the best champion estimate. This
module turns the bookmaker-spelled ``{team_label: decimal winner odds}`` map (from
``scorito_data.fetch_outright_futures``) into ``{martj42_name: P(champion)}`` summing to 1, by:

  1. N-way multiplicative de-vig (``scorito_match_model.devig_outrights``) -> ``{team_label: P}``;
  2. name-join each bookmaker label to its ``martj42_name`` using the SAME alias + exact + fuzzy
     resolver the per-match odds join uses (we reuse ``odds_join._resolve_label`` / ``_ALIASES`` so the
     two paths can never drift), then RE-NORMALIZE the resolved subset to sum 1.

The resulting dict is keyed by ``martj42_name`` so it lines up with the rest of the champion path
(``champion_pick_from_market``) AND the ``RichUniverse`` the tournament sim emits (the contrarian
field consumes it as champion-ownership — the cross-layer naming contract; see
``contrarian._assert_team_naming_consistent``).

No silent failures: an outright label that resolves to NO draw team is logged and dropped (the futures
are a superset — a book may price teams that did not qualify); but if NONE resolve we raise
``ChampionMarketError`` rather than return an empty/garbage champion source.
"""

from __future__ import annotations

from collections.abc import Mapping

import structlog
from scorito_contracts import FixtureDraw, TeamRef
from scorito_match_model import devig_outrights

from .errors import OrchestrationError
from .odds_join import _resolve_label

log = structlog.get_logger(__name__)


class ChampionMarketError(OrchestrationError):
    """The outright futures could not be de-vigged / name-joined into a champion source."""


def _martj42_pool(fixtures: FixtureDraw) -> tuple[list[str], dict[str, str]]:
    """Return (display_pool, name_to_martj42).

    ``display_pool`` is every fixture team's display / martj42 / iso3 string (the resolver's haystack,
    matching the per-match join). ``name_to_martj42`` maps each of those strings -> the team's
    ``martj42_name`` (the canonical key the rest of the champion path uses).
    """
    name_to_martj42: dict[str, str] = {}
    display_pool: list[str] = []
    for teams in fixtures.groups.values():
        for ref in teams:
            for name in (ref.display, ref.martj42_name, ref.iso3):
                if name and name not in name_to_martj42:
                    name_to_martj42[name] = ref.martj42_name
                    display_pool.append(name)
    return display_pool, name_to_martj42


def resolve_outright_labels_to_martj42(
    odds_by_label: Mapping[str, float], fixtures: FixtureDraw
) -> dict[str, float]:
    """Re-key the bookmaker-spelled outright odds map to ``{martj42_name: decimal odds}``.

    Uses the SAME alias + exact + fuzzy resolver as the per-match odds join (``odds_join._resolve_label``)
    so the two paths never drift. A label that resolves to no draw team is logged + dropped (the
    futures book is a superset of the 48 qualified teams). If two labels resolve to the SAME team
    (a book listing both, or a fuzzy collision) the SHARPER (lower) odds win — the sharper line is the
    more informative quote. Raises :class:`ChampionMarketError` if NOTHING resolves.
    """
    if not odds_by_label:
        raise ChampionMarketError("resolve_outright_labels_to_martj42: empty outright odds map.")
    display_pool, name_to_martj42 = _martj42_pool(fixtures)

    out: dict[str, float] = {}
    dropped: list[str] = []
    for label, odds in odds_by_label.items():
        disp = _resolve_label(label, display_pool)
        if disp is None:
            dropped.append(label)
            continue
        martj42 = name_to_martj42[disp]
        # On a collision keep the sharper (lower) decimal odds (the more informative line).
        if martj42 not in out or odds < out[martj42]:
            out[martj42] = float(odds)
    if not out:
        raise ChampionMarketError(
            "No outright futures label resolved to a fixture team — the champion market source is "
            f"unusable. Sample labels seen: {sorted(odds_by_label)[:8]}"
        )
    if dropped:
        log.info("champion_market.dropped_labels", n=len(dropped), sample=sorted(dropped)[:8])
    log.info("champion_market.resolved", resolved=len(out), total=len(odds_by_label))
    return out


def champion_futures_from_outrights(
    odds_by_label: Mapping[str, float], fixtures: FixtureDraw
) -> dict[str, float]:
    """``{team_label: decimal odds}`` (bookmaker spellings) -> ``{martj42_name: P(champion)}`` (sums 1).

    The end-to-end market-anchored champion source: name-join the labels to martj42_name, then N-way
    multiplicative de-vig over the RESOLVED subset (de-vigging after the join so the probabilities
    normalize over exactly the teams in our draw, not the book's full — possibly larger — field).

    NOTE on ordering: we de-vig the resolved subset rather than the full book, so dropped (unqualified)
    teams do not steal probability mass from the 48 real teams. The resolved subset's raw 1/odds are
    re-normalized to sum 1 by :func:`devig_outrights`.
    """
    resolved_odds = resolve_outright_labels_to_martj42(odds_by_label, fixtures)
    probs = devig_outrights(resolved_odds)  # martj42_name -> P(champion), sums to 1
    top = sorted(probs, key=lambda k: probs[k], reverse=True)[:5]
    log.info(
        "champion_market.futures",
        n_teams=len(probs),
        top5={t: round(probs[t], 4) for t in top},
    )
    return probs


def team_refs_by_martj42(fixtures: FixtureDraw) -> dict[str, TeamRef]:
    """``martj42_name -> TeamRef`` for every team in the draw (the champion-pick TeamRef source)."""
    return {t.martj42_name: t for teams in fixtures.groups.values() for t in teams}
