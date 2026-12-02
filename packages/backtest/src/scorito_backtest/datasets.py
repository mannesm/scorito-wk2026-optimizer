"""Runnable backtest datasets: load a past tournament from martj42 + build a point-in-time predictor.

This packages the slow-integration assembly into a production path so ``scorito backtest --gate`` has
something real to run. It is the ONLY module here that touches ``scorito_data`` (martj42) and
``scorito_match_model`` (the WP2 Dixon-Coles history model); both are imported lazily so the fast unit
suite never needs them.

TEMPORAL HYGIENE (the LOCKED property): the predictor fits the history model on ALL martj42 rows
STRICTLY before each test match's date. The fit is cached per test-date (every match on a date shares
the same strictly-prior training set), so a tournament walk-forward fits ~once per matchday, not per
match. Each fit asserts ``train_max_date < test_date`` (defence-in-depth on top of the splitter's
``TemporalLeakageError`` tripwire).

``build_datasets`` (market-free) leaves ``vs_market_rps`` None — it is the offline fast-gate path and
fetches NO odds. ``build_datasets_with_market`` additionally fetches the REAL de-vigged historical
market baseline per window (paid 10× /v4/historical, cached write-once — Build A) and attaches it as
``Dataset.market_probs`` so the paired model-vs-market RPS is populated. See
:mod:`scorito_backtest.market_baseline` for the discovery-snapshot strategy + orientation guarantee.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING

import structlog
from scorito_contracts import Match, Phase, Region, TeamRef

from .errors import EmptyDatasetError
from .walkforward import MatchRecord, Predictor

if TYPE_CHECKING:
    import pandas as pd
    from scorito_data.cache import ParquetCache
    from scorito_data.odds import OddsBudget

log = structlog.get_logger(__name__)


# The Odds API sport keys for the past tournaments (for the historical market baseline).
WC_SPORT_KEY = "soccer_fifa_world_cup"
EURO_SPORT_KEY = "soccer_uefa_european_championship"


@dataclass(frozen=True)
class TournamentWindow:
    """A named past tournament slice of martj42 results (the matches to predict/score).

    ``sport_key`` is The Odds API sport key used to fetch the historical market baseline for this
    window (defaults to the World Cup key); EURO windows override it to the European-championship key.
    """

    name: str
    tournament: str  # martj42 `tournament` column value, e.g. "FIFA World Cup"
    start: date
    end: date
    sport_key: str = WC_SPORT_KEY


# The datasets WP7 supports out of the box (all present in martj42 — research §3). WC2022 is the
# default gate dataset: a full, neutral-venue tournament with a clean ~64-match sample. The Odds API
# historical coverage starts ~June 2020, so EURO2020 (played June-July 2021) is covered.
KNOWN_WINDOWS: dict[str, TournamentWindow] = {
    "WC2022": TournamentWindow(
        "WC2022", "FIFA World Cup", date(2022, 11, 1), date(2022, 12, 31), sport_key=WC_SPORT_KEY
    ),
    "EURO2024": TournamentWindow(
        "EURO2024", "UEFA Euro", date(2024, 6, 1), date(2024, 7, 31), sport_key=EURO_SPORT_KEY
    ),
    "EURO2020": TournamentWindow(
        # Euro 2020 was played in 2021 (COVID delay).
        "EURO2020", "UEFA Euro", date(2021, 6, 1), date(2021, 7, 31), sport_key=EURO_SPORT_KEY
    ),
}


def _load_full_results() -> pd.DataFrame:
    """Load martj42 finished results (NA-scored future rows already filtered by the loader)."""
    import asyncio

    import pandas as pd
    from scorito_data.martj42 import load_history

    frames = asyncio.run(load_history())
    full: pd.DataFrame = frames.results.copy()
    full["date"] = pd.to_datetime(full["date"]).dt.date
    return full


def _records_for_window(full: pd.DataFrame, window: TournamentWindow) -> list[MatchRecord]:
    """The MatchRecords to PREDICT/SCORE for a tournament window (real martj42 team names preserved)."""
    mask = (
        (full["tournament"] == window.tournament)
        & (full["date"] >= window.start)
        & (full["date"] <= window.end)
    )
    sub = full.loc[mask].sort_values(by=["date", "home_team", "away_team"])
    recs: list[MatchRecord] = []
    for i, row in enumerate(sub.to_dict("records")):
        d: date = row["date"]
        home_name = str(row["home_team"])
        away_name = str(row["away_team"])
        neutral = _parse_neutral(row["neutral"])
        match = Match(
            match_id=f"{window.name}_{i:03d}",
            phase=Phase.GROUP,  # phase is not used by the 1X2 calibration leg
            group=None,
            home=TeamRef(iso3="HOM", display=home_name, martj42_name=home_name),
            away=TeamRef(iso3="AWY", display=away_name, martj42_name=away_name),
            kickoff_utc=datetime(d.year, d.month, d.day, 18, 0, tzinfo=UTC),
            neutral=neutral,
        )
        recs.append(
            MatchRecord(
                match=match,
                match_date=d,
                home_score=int(row["home_score"]),
                away_score=int(row["away_score"]),
                neutral=neutral,
            )
        )
    return recs


def _parse_neutral(v: object) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes"}


def history_predictor(full: pd.DataFrame, *, xi: float = 0.0019) -> Predictor:
    """A point-in-time WP2-history predictor over ``full`` martj42 results.

    Fits ``DixonColesGoalModel`` on rows STRICTLY before each test match's date; the fit is cached per
    test-date (every match on a date shares the strictly-prior training set). Teams below the model's
    min-history floor fall back to a diffuse 1/3-1/3-1/3 forecast (honest, no leak) so the rest of the
    tournament still scores. ``HistoryModel.fit`` coerces martj42's "TRUE"/"FALSE" neutral internally.
    """
    from scorito_match_model.history import HistoryModel

    cache: dict[date, object] = {}

    def _model_for(d: date) -> object:
        m = cache.get(d)
        if m is None:
            prior = full.loc[full["date"] < d]
            if prior.empty:
                raise EmptyDatasetError(
                    f"No martj42 history strictly before {d}; cannot fit a point-in-time model."
                )
            # Defence-in-depth leakage assertion (the splitter also guards this).
            assert prior["date"].max() < d, "history training set leaked a future-dated match"
            m = HistoryModel.fit(prior, xi=xi, as_of=d)
            cache[d] = m
            log.info("datasets.history_fit", test_date=str(d), n_train=int(len(prior)))
        return m

    def _predict(match: Match, _train: object) -> tuple[float, float, float]:
        d = match.kickoff_utc.date()
        model = _model_for(d)
        try:
            grid = model.grid(match)  # type: ignore[attr-defined]
        except Exception:
            return (1 / 3, 1 / 3, 1 / 3)
        return grid.home_draw_away()

    return _predict


def build_datasets(
    names: tuple[str, ...] = ("WC2022",), *, xi: float = 0.0019
) -> list:
    """Construct ``Dataset`` objects (records + point-in-time predictor) for the named tournaments.

    Loads martj42 ONCE and reuses it across every dataset (one predictor closure per dataset shares the
    same full-history frame). Raises ``EmptyDatasetError`` for an unknown name or an empty window — no
    silent skip.
    """
    from .service import Dataset

    unknown = [n for n in names if n not in KNOWN_WINDOWS]
    if unknown:
        raise EmptyDatasetError(
            f"Unknown backtest dataset(s) {unknown}; known: {sorted(KNOWN_WINDOWS)}."
        )

    full = _load_full_results()
    datasets: list[Dataset] = []
    for name in names:
        window = KNOWN_WINDOWS[name]
        recs = _records_for_window(full, window)
        if not recs:
            raise EmptyDatasetError(
                f"Dataset {name!r} ({window.tournament} {window.start}..{window.end}) has no martj42 "
                "rows — check the tournament name / window."
            )
        predictor = history_predictor(full, xi=xi)
        datasets.append(Dataset(name=name, records=recs, predictor=predictor, market_probs=None))
        log.info("datasets.built", dataset=name, n_matches=len(recs))
    return datasets


def build_datasets_with_market(
    names: tuple[str, ...] = ("WC2022",),
    *,
    xi: float = 0.0019,
    budget: OddsBudget,
    region: Region = Region.EU,
    cache: ParquetCache | None = None,
    lead_minutes: int = 120,
    discovery_hour_utc: int = 6,
) -> list:
    """Like :func:`build_datasets`, plus a REAL historical de-vigged MARKET baseline per window.

    For each window this calls :func:`market_probs_for_records` with the window's ``sport_key`` and
    attaches the resulting ``{match_id: (pH,pD,pA)}`` as ``Dataset.market_probs`` so
    ``CalibrationReport.vs_market_rps`` / ``rps_market_subset`` get populated (Build A — paired
    model-vs-market RPS over the covered matches). Historical odds are fetched from the paid 10×
    /v4/historical endpoint and cached WRITE-ONCE; re-runs replay at zero credits.

    A SHARED ``budget`` is threaded across every window so the total credit spend is bounded by one
    counter (pass an :class:`~scorito_data.odds.OddsBudget` sized for the run). ``scorito_data`` /
    ``scorito_match_model`` are imported lazily (inside :mod:`market_baseline`) so the fast unit suite
    never touches them.
    """
    from .market_baseline import market_probs_for_records
    from .service import Dataset

    unknown = [n for n in names if n not in KNOWN_WINDOWS]
    if unknown:
        raise EmptyDatasetError(
            f"Unknown backtest dataset(s) {unknown}; known: {sorted(KNOWN_WINDOWS)}."
        )

    full = _load_full_results()
    datasets: list[Dataset] = []
    for name in names:
        window = KNOWN_WINDOWS[name]
        recs = _records_for_window(full, window)
        if not recs:
            raise EmptyDatasetError(
                f"Dataset {name!r} ({window.tournament} {window.start}..{window.end}) has no martj42 "
                "rows — check the tournament name / window."
            )
        predictor = history_predictor(full, xi=xi)
        market = market_probs_for_records(
            recs,
            sport_key=window.sport_key,
            region=region,
            budget=budget,
            cache=cache,
            lead_minutes=lead_minutes,
            discovery_hour_utc=discovery_hour_utc,
        )
        datasets.append(
            Dataset(name=name, records=recs, predictor=predictor, market_probs=market or None)
        )
        log.info(
            "datasets.built_with_market",
            dataset=name,
            n_matches=len(recs),
            n_market=len(market),
            sport_key=window.sport_key,
        )
    return datasets


def market_probs_unavailable() -> Mapping[str, tuple[float, float, float]] | None:
    """Market-free path sentinel: ``build_datasets`` attaches no baseline (offline fast gate)."""
    return None
