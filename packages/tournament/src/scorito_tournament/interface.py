"""Public interface: the simulator Protocol + the forecast output types.

``TournamentForecast`` is proposed as a NEW shared contract (WP5 §7 OPEN). It is defined LOCALLY
here for now (not in ``scorito_contracts``) to avoid a contracts edit from a subagent — see the
returned ``contract_gap`` note. ``ChampionPick`` IS the existing contract and is produced by the
service helpers.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict
from scorito_contracts import GroupStandingProbs, Phase

from .strengths import TeamStrength


class ProbBand(BaseModel):
    """A Monte-Carlo probability estimate with its standard error (the +/- band)."""

    model_config = ConfigDict(frozen=True)

    p: float
    se: float  # standard error of the Monte-Carlo estimate (sqrt(p(1-p)/n))

    def within(self, target: float, *, tolerance: float = 0.0, k: float = 1.0) -> bool:
        """True if ``target`` lies within ``k`` standard errors (+ tolerance) of the estimate."""
        return abs(self.p - target) <= k * self.se + tolerance


class TournamentForecast(BaseModel):
    """Aggregate Monte-Carlo output: champion / reach-phase probabilities + group standings + bands.

    *   ``p_champion``    : iso3/team -> ProbBand  (== P(reach a "winner" phase)).
    *   ``p_reach``       : Phase -> team -> ProbBand  (P(team reaches that KO phase, i.e. plays in it).
    *   ``group_standings``: group letter -> GroupStandingProbs (per-team P(1st/2nd/3rd/4th)).
    *   bookkeeping: ``n_simulations``, ``seed``, ``crn`` flag, ``provenance``.
    """

    model_config = ConfigDict(frozen=True)

    p_champion: dict[str, ProbBand]
    p_reach: dict[Phase, dict[str, ProbBand]]
    group_standings: dict[str, GroupStandingProbs]
    n_simulations: int
    seed: int
    crn: bool = True
    provenance: tuple[str, ...] = ()

    def champion(self) -> tuple[str, ProbBand]:
        """The team with the highest simulated P(champion)."""
        team = max(self.p_champion, key=lambda t: self.p_champion[t].p)
        return team, self.p_champion[team]


@runtime_checkable
class TournamentSimulator(Protocol):
    """The backend WP6/WP7 import. ``MonteCarloTournament`` is the default implementation."""

    def forecast(
        self,
        strengths: Mapping[str, TeamStrength],
        *,
        n_sims: int,
        seed: int,
        crn: bool = True,
    ) -> TournamentForecast: ...
