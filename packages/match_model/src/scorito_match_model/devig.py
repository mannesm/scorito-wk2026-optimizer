"""Multiplicative de-vig of a 1X2 + Over/Under 2.5 book (ADR-0004; R5 LOCKED).

We wrap ``penaltyblog.implied.calculate_implied`` with ``ImpliedMethod.MULTIPLICATIVE`` for both
markets, de-vigging the 1X2 book (3 outcomes) and the O/U-2.5 book (2 outcomes) *separately* —
they are independent books, not one joint market. The 1X2 and O/U probabilities each normalize to
sum 1; we expose ``p_home/p_draw/p_away`` and ``p_over_2_5``.

A 2-way ``h2h`` (no draw) is a degenerate book — we raise ``DevigError`` so the service can route to
the history fallback (the draw cannot be recovered from a 2-way 1X2 without extra modeling; OPEN §7).
"""

from __future__ import annotations

from collections.abc import Mapping

import penaltyblog as pb
import structlog
from scorito_contracts import DevigResult, MarketKey, OddsSnapshot

from .config import MatchModelSettings, get_match_model_settings
from .errors import DevigError

log = structlog.get_logger(__name__)

# Canonical 1X2 outcome labels (The Odds API uses team names; we also accept these synonyms).
_HOME_LABELS = {"home", "1", "h"}
_DRAW_LABELS = {"draw", "x", "tie", "d"}
_AWAY_LABELS = {"away", "2", "a"}
_OVER_LABELS = {"over", "o"}
_UNDER_LABELS = {"under", "u"}

_TOTALS_LINE = 2.5


def _multiplicative(odds: list[float]) -> list[float]:
    """De-vig a list of decimal odds multiplicatively → probabilities summing to 1."""
    res = pb.implied.calculate_implied(
        odds, method=pb.implied.ImpliedMethod.MULTIPLICATIVE, odds_format=pb.implied.OddsFormat.DECIMAL
    )
    return list(res.probabilities)


def _classify(label: str, *, allowed: set[str]) -> bool:
    return label.strip().lower() in allowed


def _extract_1x2(
    outcomes: dict[str, float], home_team: str | None, away_team: str | None
) -> tuple[float, float, float]:
    """Pull (home, draw, away) decimal odds from a 1X2 outcome map.

    Accepts canonical labels (home/draw/away, 1/X/2) and falls back to matching the team names
    (The Odds API labels h2h outcomes with the team display names).
    """
    home = draw = away = None
    for label, price in outcomes.items():
        low = label.strip().lower()
        if _classify(label, allowed=_DRAW_LABELS):
            draw = price
        elif _classify(label, allowed=_HOME_LABELS):
            home = price
        elif _classify(label, allowed=_AWAY_LABELS):
            away = price
        elif home_team and low == home_team.strip().lower():
            home = price
        elif away_team and low == away_team.strip().lower():
            away = price
    if home is None or draw is None or away is None:
        raise DevigError(
            f"1X2 book missing an outcome (home={home}, draw={draw}, away={away}); "
            f"labels seen: {sorted(outcomes)}"
        )
    return float(home), float(draw), float(away)


def _extract_over_under(outcomes: dict[str, float]) -> tuple[float, float]:
    # Match by prefix so both canonical "Over"/"Under" and legacy "Over 2.25" labels parse.
    over = under = None
    for label, price in outcomes.items():
        low = label.strip().lower()
        if low.startswith("over") or low in _OVER_LABELS:
            over = price
        elif low.startswith("under") or low in _UNDER_LABELS:
            under = price
    if over is None or under is None:
        raise DevigError(
            f"Totals book missing over/under (over={over}, under={under}); "
            f"labels seen: {sorted(outcomes)}"
        )
    return float(over), float(under)


def _pick_totals(
    snapshot: OddsSnapshot, preferred: str
) -> tuple[dict[str, float], str, float] | None:
    """Pick the O/U quote whose line is nearest 2.5 (the canonical line), preferring `preferred`.

    The Odds API serves whatever main total a book posts (2.25 / 2.5 / 2.75); the de-vig/invert math
    is line-aware via DevigResult.total_line, so we choose the closest line rather than assuming 2.5.
    """
    cands = [q for q in snapshot.quotes if q.market == MarketKey.TOTALS.value]
    if not cands:
        return None

    def sort_key(q: object) -> tuple[float, int]:
        line = q.point if q.point is not None else _TOTALS_LINE  # type: ignore[attr-defined]
        pref = 0 if q.bookmaker.strip().lower() == preferred.strip().lower() else 1  # type: ignore[attr-defined]
        return (abs(line - _TOTALS_LINE), pref)

    best = min(cands, key=sort_key)
    line = best.point if best.point is not None else _TOTALS_LINE
    return dict(best.outcomes), best.bookmaker, float(line)


def _pick_quotes(
    snapshot: OddsSnapshot, market_keys: tuple[str, ...], preferred: str
) -> tuple[dict[str, float], str] | None:
    """Return (outcomes, bookmaker) for the first matching market, preferring `preferred` book."""
    matches = [q for q in snapshot.quotes if q.market in market_keys]
    if not matches:
        return None
    for q in matches:
        if q.bookmaker.strip().lower() == preferred.strip().lower():
            return dict(q.outcomes), q.bookmaker
    # deterministic fallback: first available (caller can pre-aggregate to median upstream)
    chosen = matches[0]
    return dict(chosen.outcomes), chosen.bookmaker


_H2H_KEYS = (MarketKey.H2H.value, MarketKey.H2H_3WAY.value)


def _pick_1x2(snapshot: OddsSnapshot, preferred: str) -> tuple[dict[str, float], str] | None:
    """Pick a 3-way 1X2 quote (>=3 outcomes, i.e. a draw present) from h2h/h2h_3_way.

    Soccer on The Odds API only serves ``h2h`` and it IS 3-way, so we detect a true 1X2 by outcome
    count, not by the market key. Prefers `preferred` bookmaker; deterministic fallback otherwise.
    """
    candidates = [q for q in snapshot.quotes if q.market in _H2H_KEYS and len(q.outcomes) >= 3]
    if not candidates:
        return None
    for q in candidates:
        if q.bookmaker.strip().lower() == preferred.strip().lower():
            return dict(q.outcomes), q.bookmaker
    chosen = candidates[0]
    return dict(chosen.outcomes), chosen.bookmaker


def devig(
    odds: OddsSnapshot,
    method: str = "multiplicative",
    *,
    settings: MatchModelSettings | None = None,
    home_team: str | None = None,
    away_team: str | None = None,
) -> DevigResult:
    """De-vig a 1X2 + O/U-2.5 book multiplicatively into a ``DevigResult``.

    Raises ``DevigError`` if the required 1X2 (3-way) or totals book is missing/degenerate. A 2-way
    ``h2h`` (no draw) is treated as degenerate (→ route to history).
    """
    if method != "multiplicative":
        raise DevigError(f"Only multiplicative de-vig is supported (ADR-0004); got {method!r}")
    settings = settings or get_match_model_settings()

    # 1X2 book: detect a 3-way book (draw present) from h2h/h2h_3_way by outcome count. A bare 2-way
    # h2h (no draw) is degenerate -> raise (route to history).
    three_way = _pick_1x2(odds, settings.preferred_bookmaker)
    if three_way is None:
        if any(q.market in _H2H_KEYS for q in odds.quotes):
            raise DevigError(
                "Only a 2-way h2h book (no draw) is present; cannot de-vig a 1X2 — route to history."
            )
        raise DevigError(f"No 1X2 (h2h) book in snapshot for match {odds.match_id}.")
    h2h_outcomes, h2h_book = three_way

    totals = _pick_totals(odds, settings.preferred_bookmaker)
    if totals is None:
        raise DevigError(f"No TOTALS (O/U) book in snapshot for match {odds.match_id}.")
    tot_outcomes, tot_book, total_line = totals

    home_o, draw_o, away_o = _extract_1x2(h2h_outcomes, home_team, away_team)
    over_o, under_o = _extract_over_under(tot_outcomes)

    p_home, p_draw, p_away = _multiplicative([home_o, draw_o, away_o])
    p_over, _p_under = _multiplicative([over_o, under_o])

    log.info(
        "devig",
        match_id=odds.match_id,
        h2h_book=h2h_book,
        totals_book=tot_book,
        p_home=p_home,
        p_draw=p_draw,
        p_away=p_away,
        p_over_2_5=p_over,
        total_line=total_line,
    )
    return DevigResult(
        p_home=p_home,
        p_draw=p_draw,
        p_away=p_away,
        p_over_2_5=p_over,
        total_line=total_line,
        method="multiplicative",
    )


def devig_outrights(odds_by_team: Mapping[str, float]) -> dict[str, float]:
    """N-way multiplicative de-vig of a tournament-winner (outrights) book → P(champion) per team.

    Multiplicative de-vig over an arbitrary number of mutually-exclusive outcomes: the implied
    probability of each team is ``1/odds_i`` and we normalize so the de-vigged probabilities sum to 1
    (this strips the bookmaker overround, which for a long outright book is large — the raw 1/odds sum
    is well above 1). This is the same family as the 1X2/O-U de-vig (ADR-0004), generalized to k-way.

    ``odds_by_team`` maps a team label -> decimal winner odds (> 1). Returns ``{team: p_champion}``
    summing to 1 (the keys are passed through unchanged — name-joining to martj42_name is the caller's
    job). Raises :class:`DevigError` on an empty book or any non-finite / non-positive (<= 1) odd
    (decimal odds for a real outcome are always > 1; a value <= 1 signals corrupt input — no silent
    pass-through). A 1-team book de-vigs to ``{team: 1.0}``.
    """
    if not odds_by_team:
        raise DevigError("devig_outrights: empty outrights book (no team odds).")
    teams = list(odds_by_team)
    bad = {t: odds_by_team[t] for t in teams if not (odds_by_team[t] > 1.0)}
    if bad:
        raise DevigError(
            f"devig_outrights: decimal winner odds must be > 1 for every team; bad entries: "
            f"{dict(list(bad.items())[:8])}"
        )
    odds = [float(odds_by_team[t]) for t in teams]
    probs = _multiplicative(odds)
    out = dict(zip(teams, probs, strict=True))
    log.info(
        "devig_outrights",
        n_teams=len(out),
        overround=round(sum(1.0 / o for o in odds), 4),
        top=sorted(out, key=lambda k: out[k], reverse=True)[:5],
    )
    return out


def devig_books_used(odds: OddsSnapshot, *, settings: MatchModelSettings | None = None) -> list[str]:
    """Bookmaker provenance for the books actually used (for ScoreGrid.provenance)."""
    settings = settings or get_match_model_settings()
    used: list[str] = []
    tw = _pick_1x2(odds, settings.preferred_bookmaker)
    if tw is not None:
        used.append(f"h2h:{tw[1]}")
    to = _pick_quotes(odds, (MarketKey.TOTALS.value,), settings.preferred_bookmaker)
    if to is not None:
        used.append(f"totals:{to[1]}")
    return used
