"""``MonteCarloTournament`` — the default TournamentSimulator + champion-pick helpers.

Runs N strength-draw simulations (CRN-seeded), aggregates per-team P(champion), P(reach phase) for
each KO round, and per-group standing probabilities, each with the Monte-Carlo standard error. Also
provides the ``champion_pick_*`` helpers that map a forecast (or a market-futures fallback) into the
contract ``ChampionPick``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Mapping, Sequence

import structlog
from scorito_contracts import (
    ChampionPick,
    GroupStandingProbs,
    Phase,
    ScoringRules,
    TeamRef,
    get_settings,
)

from .errors import SimulationError
from .format_2026 import GROUP_LETTERS, KO_PHASES, TournamentFormat, load_format
from .interface import ProbBand, TournamentForecast
from .simulate import RichUniverse, SimUniverse, child_rng, simulate_one, simulate_one_rich
from .strengths import TeamStrength, validate_strengths

log = structlog.get_logger(__name__)

# Default simulation count (WP5 §7 provisional). A few x10^4 gives champion-prob SE ~ <=0.5pp.
DEFAULT_N_SIMS = 20_000


def _proband(count: int, n: int) -> ProbBand:
    """Binomial probability estimate + standard error sqrt(p(1-p)/n)."""
    p = count / n
    se = math.sqrt(max(p * (1.0 - p), 0.0) / n) if n > 0 else 0.0
    return ProbBand(p=p, se=se)


class MonteCarloTournament:
    """Default backend implementing the ``TournamentSimulator`` Protocol.

    Construct with an explicit :class:`TournamentFormat` (and tiebreaker order) for tests, or call
    :meth:`from_config` to load the real WC2026 draw + verified tiebreakers from disk.
    """

    def __init__(
        self,
        fmt: TournamentFormat,
        tiebreakers: Sequence[str],
        *,
        fifa_rank: Mapping[str, int] | None = None,
        rho: float = 0.0,
    ) -> None:
        if not tiebreakers:
            raise SimulationError("tiebreakers must be a non-empty ordered list.")
        self.fmt = fmt
        self.tiebreakers = tuple(tiebreakers)
        self.fifa_rank = dict(fifa_rank) if fifa_rank else None
        self.rho = rho

    @classmethod
    def from_config(
        cls,
        *,
        scoring_rules: ScoringRules | None = None,
        fifa_rank: Mapping[str, int] | None = None,
        rho: float = 0.0,
    ) -> MonteCarloTournament:
        fmt = load_format()
        if scoring_rules is None:
            scoring_rules = ScoringRules.from_yaml(get_settings().scoring_rules_path)
        tiebreakers = scoring_rules.standings_tiebreakers
        if not tiebreakers:
            raise SimulationError(
                "ScoringRules.standings_tiebreakers is empty; cannot rank groups."
            )
        return cls(fmt, tiebreakers, fifa_rank=fifa_rank, rho=rho)

    # ---- raw per-sim stream (CRN sharing) ------------------------------------

    def simulate(
        self,
        strengths: Mapping[str, TeamStrength],
        *,
        n_sims: int,
        seed: int,
        crn: bool = True,
    ) -> Iterator[SimUniverse]:
        """Yield ``n_sims`` :class:`SimUniverse` records (the raw stream WP6/WP7 can replay)."""
        teams = list(self.fmt.all_teams())
        validate_strengths(teams, strengths)
        for k in range(n_sims):
            rng = child_rng(seed, k, crn)
            yield simulate_one(
                self.fmt,
                strengths,
                self.tiebreakers,
                rng,
                fifa_rank=self.fifa_rank,
                rho=self.rho,
            )

    def simulate_rich(
        self,
        strengths: Mapping[str, TeamStrength],
        *,
        n_sims: int,
        seed: int,
        crn: bool = True,
    ) -> Iterator[RichUniverse]:
        """Yield ``n_sims`` :class:`RichUniverse` records — the CRN tensor the WP9 joint optimizer scores.

        Same CRN scheme as :meth:`simulate` (universe #k is driven by the identical ``child_rng(seed,k)``)
        so a ``RichUniverse`` reproduces its ``SimUniverse`` counterpart's champion/reached/group_rank
        exactly, while additionally carrying the realized group scorelines, finishing tables, and
        per-team group goals needed to score a candidate ``Entry`` on each sampled universe (ADR-0012).
        """
        teams = list(self.fmt.all_teams())
        validate_strengths(teams, strengths)
        for k in range(n_sims):
            rng = child_rng(seed, k, crn)
            yield simulate_one_rich(
                self.fmt,
                strengths,
                self.tiebreakers,
                rng,
                fifa_rank=self.fifa_rank,
                rho=self.rho,
            )

    def universe(
        self, strengths: Mapping[str, TeamStrength], sim_index: int, seed: int, crn: bool = True
    ) -> SimUniverse:
        """Reproduce a single "universe #k" (CRN: identical given the same seed)."""
        teams = list(self.fmt.all_teams())
        validate_strengths(teams, strengths)
        rng = child_rng(seed, sim_index, crn)
        return simulate_one(
            self.fmt, strengths, self.tiebreakers, rng, fifa_rank=self.fifa_rank, rho=self.rho
        )

    # ---- the aggregate forecast ----------------------------------------------

    def forecast(
        self,
        strengths: Mapping[str, TeamStrength],
        *,
        n_sims: int = DEFAULT_N_SIMS,
        seed: int = 0,
        crn: bool = True,
    ) -> TournamentForecast:
        """Run ``n_sims`` simulations and aggregate into a :class:`TournamentForecast`."""
        if n_sims <= 0:
            raise SimulationError(f"n_sims must be positive; got {n_sims}.")
        teams = list(self.fmt.all_teams())
        validate_strengths(teams, strengths)

        t0 = time.perf_counter()
        champ_count: dict[str, int] = {t: 0 for t in teams}
        # reach_count[phase][team] = number of sims the team played in (reached) that KO phase.
        reach_count: dict[Phase, dict[str, int]] = {ph: {t: 0 for t in teams} for ph in KO_PHASES}
        # rank_count[team][pos-1] = sims the team finished in that group position.
        rank_count: dict[str, list[int]] = {t: [0, 0, 0, 0] for t in teams}

        for u in self.simulate(strengths, n_sims=n_sims, seed=seed, crn=crn):
            champ_count[u.champion] += 1
            for t, reached in u.reached.items():
                ri = _phase_index(reached)
                for ph in KO_PHASES:
                    if _phase_index(ph) <= ri:
                        reach_count[ph][t] += 1
            for t, pos in u.group_rank.items():
                rank_count[t][pos - 1] += 1

        p_champion = {t: _proband(champ_count[t], n_sims) for t in teams}
        p_reach = {
            ph: {t: _proband(reach_count[ph][t], n_sims) for t in teams} for ph in KO_PHASES
        }
        group_standings = self._aggregate_standings(rank_count, n_sims)

        elapsed = time.perf_counter() - t0
        top = sorted(teams, key=lambda t: champ_count[t], reverse=True)[:5]
        log.info(
            "tournament.forecast",
            n_sims=n_sims,
            seed=seed,
            crn=crn,
            wall_s=round(elapsed, 2),
            top5_champions={t: round(p_champion[t].p, 4) for t in top},
        )
        return TournamentForecast(
            p_champion=p_champion,
            p_reach=p_reach,
            group_standings=group_standings,
            n_simulations=n_sims,
            seed=seed,
            crn=crn,
            provenance=(
                "tournament.MonteCarloTournament",
                f"tiebreakers={','.join(self.tiebreakers)}",
                f"annex_c_provisional={self.fmt.thirds_slotting.provisional}",
            ),
        )

    def _aggregate_standings(
        self, rank_count: dict[str, list[int]], n_sims: int
    ) -> dict[str, GroupStandingProbs]:
        out: dict[str, GroupStandingProbs] = {}
        for letter in GROUP_LETTERS:
            gteams = list(self.fmt.groups[letter])
            probs: dict[str, tuple[float, float, float, float]] = {}
            for t in gteams:
                row = rank_count[t]
                probs[t] = (
                    row[0] / n_sims,
                    row[1] / n_sims,
                    row[2] / n_sims,
                    row[3] / n_sims,
                )
            out[letter] = GroupStandingProbs(
                group=letter,
                probs=probs,
                method="simulate",
                tiebreakers=self.tiebreakers,
                provenance=("tournament.MonteCarloTournament",),
            )
        return out


def _phase_index(phase: Phase) -> int:
    order = (Phase.GROUP, *KO_PHASES)
    return order.index(phase)


# ---- ChampionPick helpers ----------------------------------------------------


def champion_pick_from_forecast(
    forecast: TournamentForecast,
    rules: ScoringRules,
    team_ref: TeamRef,
    *,
    team_key: str | None = None,
) -> ChampionPick:
    """Build a contract ``ChampionPick`` from the model forecast for a chosen team.

    ``team_ref`` is the canonical TeamRef to embed; ``team_key`` is the forecast key (defaults to the
    one matching ``team_ref.display`` or ``team_ref.iso3``). ``expected_points = p_champion *
    champion_bonus`` (the bonus VALUE comes from ``ScoringRules``, never hardcoded). If ``team_key``
    is omitted the highest-P(champion) team is used.
    """
    if team_key is None:
        key = _resolve_forecast_key(forecast, team_ref)
    else:
        key = team_key
    if key not in forecast.p_champion:
        raise SimulationError(f"Team key {key!r} not in forecast champion probabilities.")
    p = forecast.p_champion[key].p
    return ChampionPick(
        team=team_ref,
        p_champion=p,
        expected_points=p * rules.champion_bonus.value,
        ownership_estimate=None,
    )


def best_champion_pick_from_forecast(
    forecast: TournamentForecast,
    rules: ScoringRules,
    team_refs: Mapping[str, TeamRef],
) -> ChampionPick:
    """The model's single best champion bet: the team maximizing P(champion).

    ``team_refs`` maps forecast keys -> TeamRef. Raises if the top team has no TeamRef.
    """
    key, band = forecast.champion()
    if key not in team_refs:
        raise SimulationError(f"No TeamRef supplied for top champion key {key!r}.")
    return ChampionPick(
        team=team_refs[key],
        p_champion=band.p,
        expected_points=band.p * rules.champion_bonus.value,
        ownership_estimate=None,
    )


def champion_pick_from_market(
    futures: Mapping[str, float],
    rules: ScoringRules,
    team_refs: Mapping[str, TeamRef],
) -> ChampionPick:
    """Fallback path: pick the champion from de-vigged market outright probabilities.

    ``futures`` maps team key -> de-vigged P(champion) (should sum ~1). Picks the highest-probability
    team. Used by WP6 when WP5's simulator is not run. No simulation involved — graceful degradation.
    """
    if not futures:
        raise SimulationError("champion_pick_from_market: empty futures mapping.")
    total = sum(futures.values())
    if total <= 0:
        raise SimulationError("champion_pick_from_market: futures probabilities sum to <= 0.")
    key = max(futures, key=lambda t: futures[t])
    p = futures[key] / total  # renormalize defensively (de-vig should already sum ~1)
    if key not in team_refs:
        raise SimulationError(f"No TeamRef supplied for market top team {key!r}.")
    return ChampionPick(
        team=team_refs[key],
        p_champion=p,
        expected_points=p * rules.champion_bonus.value,
        ownership_estimate=None,
    )


def _resolve_forecast_key(forecast: TournamentForecast, team_ref: TeamRef) -> str:
    for candidate in (team_ref.display, team_ref.iso3, team_ref.martj42_name):
        if candidate in forecast.p_champion:
            return candidate
    raise SimulationError(
        f"Could not match TeamRef {team_ref.iso3!r}/{team_ref.display!r} to a forecast key."
    )
