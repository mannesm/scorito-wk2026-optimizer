"""penaltyblog Dixon-Coles history fallback (used only for marketless/illiquid matches).

Fit ``pb.models.DixonColesGoalModel`` on martj42 international results with ``dixon_coles_weights``
time-decay and per-match ``neutral_venue`` passed through at fit time. At predict time, neutrality
is driven by ``Match.neutral`` (host home games MEX/CAN/USA → neutral_venue=False; everything else
True). Emits a ScoreGrid(source=HISTORY).

This is a FALLBACK only (ADR-0003). penaltyblog fitting is comparatively slow; keep tests light.
"""

from __future__ import annotations

from collections import Counter
from datetime import date
from typing import TYPE_CHECKING, Any

import structlog
from scorito_contracts import GridSource, Match, ScoreGrid

from .config import MatchModelSettings, get_match_model_settings
from .errors import HistoryFitError

if TYPE_CHECKING:
    import pandas as pd

log = structlog.get_logger(__name__)

# Expected martj42 results.csv columns (subset we rely on).
_COL_DATE = "date"
_COL_HOME = "home_team"
_COL_AWAY = "away_team"
_COL_HOME_SCORE = "home_score"
_COL_AWAY_SCORE = "away_score"
_COL_NEUTRAL = "neutral"

_TRUTHY = {"true", "1", "yes", "t"}


def _as_bool(v: object) -> int:
    """Coerce martj42's neutral value ("TRUE"/"FALSE", bool, int, NaN) to 0/1."""
    if isinstance(v, bool):
        return int(v)
    return 1 if str(v).strip().lower() in _TRUTHY else 0


class HistoryModel:
    """Wraps a fitted penaltyblog DixonColesGoalModel for fallback grid generation."""

    def __init__(
        self,
        model: Any,
        team_match_counts: Counter[str],
        *,
        xi: float,
        n_matches: int,
        settings: MatchModelSettings,
    ) -> None:
        self._model = model
        self._team_counts = team_match_counts
        self._xi = xi
        self._n_matches = n_matches
        self._settings = settings

    @property
    def fitted_params(self) -> dict[str, Any]:
        return self._model.get_params()

    @classmethod
    def fit(
        cls,
        results: pd.DataFrame,
        xi: float = 0.0019,
        as_of: date | None = None,
        *,
        settings: MatchModelSettings | None = None,
    ) -> HistoryModel:
        """Fit a Dixon-Coles model with time-decay weights on martj42 results.

        ``results`` must have the martj42 columns. Future fixtures (NA scores) are filtered. Raises
        HistoryFitError on an empty/short frame or a penaltyblog fit failure.
        """
        import numpy as np
        import pandas as pd
        import penaltyblog as pb

        settings = settings or get_match_model_settings()

        missing = {
            _COL_DATE,
            _COL_HOME,
            _COL_AWAY,
            _COL_HOME_SCORE,
            _COL_AWAY_SCORE,
        } - set(results.columns)
        if missing:
            raise HistoryFitError(f"martj42 frame missing columns: {sorted(missing)}")

        df = results.copy()
        df = df.dropna(subset=[_COL_HOME_SCORE, _COL_AWAY_SCORE])
        if df.empty:
            raise HistoryFitError("No completed historical matches after dropping NA scores.")

        df[_COL_DATE] = pd.to_datetime(df[_COL_DATE])
        df = df.sort_values(_COL_DATE)
        # WRITABLE copies: pandas-backed int arrays are read-only and penaltyblog's Cython loss
        # requires a writable buffer for goals/neutral (else "buffer source array is read-only").
        goals_home = np.array(df[_COL_HOME_SCORE].astype(int).to_numpy(), dtype=np.int64, copy=True)
        goals_away = np.array(df[_COL_AWAY_SCORE].astype(int).to_numpy(), dtype=np.int64, copy=True)
        teams_home = df[_COL_HOME].astype(str).to_numpy()
        teams_away = df[_COL_AWAY].astype(str).to_numpy()

        if _COL_NEUTRAL in df.columns:
            # martj42's `neutral` is "TRUE"/"FALSE" strings (also handle bool/int/NaN) — a plain
            # .astype(int) would crash on the strings. Coerce robustly to 0/1.
            neutral = np.array(
                [_as_bool(v) for v in df[_COL_NEUTRAL].tolist()], dtype=np.int64
            )
        else:
            neutral = np.zeros(len(df), dtype=np.int64)

        anchor = pd.Timestamp(as_of) if as_of is not None else df[_COL_DATE].max()
        # dixon_coles_weights expects datetime-like dates + a base_date anchor; it computes the
        # day-diff (and thus the exp(-xi * age) decay) internally. Pin base_date = as_of for
        # point-in-time fits (avoids look-ahead in WP7 walk-forward).
        dates = [ts.to_pydatetime() for ts in df[_COL_DATE]]
        weights = pb.models.dixon_coles_weights(dates, xi=xi, base_date=anchor.to_pydatetime())

        try:
            model = pb.models.DixonColesGoalModel(
                goals_home,
                goals_away,
                teams_home,
                teams_away,
                weights=weights,
                neutral_venue=neutral,
            )
            model.fit()
        except Exception as e:  # penaltyblog raises plain exceptions
            raise HistoryFitError(f"penaltyblog DixonColesGoalModel fit failed: {e!r}") from e

        counts: Counter[str] = Counter()
        counts.update(teams_home.tolist())
        counts.update(teams_away.tolist())

        log.info("history_fit", n_matches=len(df), xi=xi, as_of=str(anchor.date()))
        return cls(
            model,
            counts,
            xi=xi,
            n_matches=len(df),
            settings=settings,
        )

    def _assert_team_known(self, name: str) -> None:
        n = self._team_counts.get(name, 0)
        if n < self._settings.history_min_matches:
            raise HistoryFitError(
                f"Team {name!r} has {n} historical matches (< history_min_matches="
                f"{self._settings.history_min_matches}); refusing a low-confidence history grid."
            )

    def grid(self, match: Match, max_goals: int | None = None) -> ScoreGrid:
        """Predict a ScoreGrid(source=HISTORY) for ``match`` using its martj42 team names.

        Neutrality comes from ``Match.neutral`` (host home games → neutral_venue=False).
        Raises HistoryFitError if either team is below the min-history floor or predict fails.
        """
        max_goals = max_goals if max_goals is not None else self._settings.max_goals
        home_name = match.home.martj42_name
        away_name = match.away.martj42_name
        self._assert_team_known(home_name)
        self._assert_team_known(away_name)

        try:
            fg = self._model.predict(
                home_name,
                away_name,
                max_goals=max_goals,
                normalize=True,
                neutral_venue=match.neutral,
            )
        except Exception as e:
            raise HistoryFitError(
                f"penaltyblog predict failed for {home_name} vs {away_name}: {e!r}"
            ) from e

        grid = _football_grid_to_score_grid(
            fg, match.match_id, max_goals, neutral=match.neutral, xi=self._xi
        )
        log.info(
            "history_grid",
            match_id=match.match_id,
            home=home_name,
            away=away_name,
            neutral=match.neutral,
            source="history",
        )
        return grid


def _football_grid_to_score_grid(
    fg: Any, match_id: str, max_goals: int, *, neutral: bool, xi: float
) -> ScoreGrid:
    """Convert a penaltyblog FootballProbabilityGrid into a contracts ScoreGrid."""
    import numpy as np

    # penaltyblog 1.11 FootballProbabilityGrid exposes the score matrix as `.grid` (home x away).
    raw = getattr(fg, "grid", None)
    if raw is None:
        raise HistoryFitError("FootballProbabilityGrid did not expose a score matrix (.grid).")
    arr = np.asarray(raw, dtype=float)
    if arr.ndim != 2:
        raise HistoryFitError(f"Unexpected score-matrix shape from penaltyblog: {arr.shape}.")
    total = float(arr.sum())
    if total <= 0:
        raise HistoryFitError("penaltyblog score matrix has non-positive mass.")
    arr = arr / total
    matrix = tuple(tuple(float(p) for p in row) for row in arr)

    lam = float(getattr(fg, "home_goal_expectation", 0.0) or 0.0)
    mu = float(getattr(fg, "away_goal_expectation", 0.0) or 0.0)

    return ScoreGrid(
        match_id=match_id,
        max_goals=arr.shape[0] - 1,
        matrix=matrix,
        lambda_home=lam or None,
        lambda_away=mu or None,
        rho=None,
        source=GridSource.HISTORY,
        provenance=("penaltyblog:DixonColesGoalModel", f"xi={xi}", f"neutral_venue={neutral}"),
    )
