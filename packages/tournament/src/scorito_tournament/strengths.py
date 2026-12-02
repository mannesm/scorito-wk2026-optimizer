"""Per-team strength model + a fast match-outcome (scoreline) sampler.

The package INPUT is a dict ``team -> TeamStrength`` (the pipeline derives these from market group
λ or Elo; tests use synthetic strengths). A team's strength is an attack rate and a defence rate on
a log scale, so the expected goals in a match are a clean product of one team's attack and the
other's defence (plus a home/neutral term for host games).

The match sampler draws a concrete ``(home_goals, away_goals)`` from independent Poissons whose
means come from the two strengths. Independent Poisson is intentionally simple and fast (the brief
says "independent/bivariate Poisson is fine; keep it simple"); the optional ``rho`` adds a
Dixon-Coles-style low-score correction at draw time without a per-match solve.

Crucially for the methodology (R4): a team's strength is drawn ONCE per simulation (a single latent
"form" offset, ``perturb``), then re-used across all of that team's matches — so a team that draws
strong wins more in the group AND advances further. The perturbation is the market-anchored
uncertainty sample (a per-team normal offset on the log rate), NOT a per-match parametric bootstrap.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .errors import StrengthError

# Baseline expected goals per team in a neutral, evenly-matched match.
BASE_GOALS: float = 1.3
# Default host home-advantage: extra log-goals added to the host's attack (and removed from its
# defence concession) when it plays a non-neutral home game. ~exp(0.25) ≈ +28% scoring.
DEFAULT_HOME_ADV: float = 0.25
# Default per-team strength-draw dispersion (log scale): the market-implied "form" uncertainty
# sampled once per simulation. Tuned small so it perturbs, not dominates, the central estimate.
DEFAULT_STRENGTH_SIGMA: float = 0.18


class TeamStrength(BaseModel):
    """A team's latent attack/defence rating on the log-goals scale.

    ``attack``  : log-multiplier on goals this team SCORES (higher = scores more).
    ``defence`` : log-multiplier on goals this team CONCEDES (LOWER = concedes fewer, i.e. better).
    ``sigma``   : per-team strength-draw dispersion (uncertainty band) sampled once per simulation.

    A single overall "rating" can be mapped here via :meth:`from_rating`.
    """

    model_config = ConfigDict(frozen=True)

    attack: float = 0.0
    defence: float = 0.0
    sigma: float = Field(default=DEFAULT_STRENGTH_SIGMA, ge=0.0)

    @classmethod
    def from_rating(cls, rating: float, *, sigma: float = DEFAULT_STRENGTH_SIGMA) -> TeamStrength:
        """Map a single scalar rating (higher = better) to symmetric attack/defence log offsets.

        A strong team both scores more (attack up) and concedes less (defence down) by ``rating/2``.
        """
        return cls(attack=rating / 2.0, defence=-rating / 2.0, sigma=sigma)


def validate_strengths(teams: list[str], strengths: Mapping[str, TeamStrength]) -> None:
    """Every team in the draw must have a finite strength. Raise ``StrengthError`` otherwise."""
    missing = [t for t in teams if t not in strengths]
    if missing:
        raise StrengthError(f"Missing strength for {len(missing)} team(s): {sorted(missing)}")
    for t in teams:
        s = strengths[t]
        if not (math.isfinite(s.attack) and math.isfinite(s.defence) and math.isfinite(s.sigma)):
            raise StrengthError(f"Non-finite strength for team {t!r}: {s}")


def draw_perturbed_attacks_defences(
    teams: list[str],
    strengths: Mapping[str, TeamStrength],
    rng: np.random.Generator,
) -> tuple[dict[str, float], dict[str, float]]:
    """Draw each team's latent form ONCE for this simulation (the R4 strength-draw).

    Returns ``(attack[team], defence[team])`` after adding a single per-team normal offset (scaled by
    that team's ``sigma``) to its attack and SUBTRACTING it from its defence — so a positive draw
    makes the team uniformly stronger (scores more, concedes less) and the offset is shared across
    ALL of that team's matches this simulation (coherent cross-match correlation).
    """
    attack: dict[str, float] = {}
    defence: dict[str, float] = {}
    for t in teams:
        s = strengths[t]
        offset = rng.normal(0.0, s.sigma) if s.sigma > 0 else 0.0
        attack[t] = s.attack + offset
        defence[t] = s.defence - offset
    return attack, defence


def expected_goals(
    home: str,
    away: str,
    attack: Mapping[str, float],
    defence: Mapping[str, float],
    *,
    home_is_host: bool = False,
    neutral: bool = True,
    home_adv: float = DEFAULT_HOME_ADV,
) -> tuple[float, float]:
    """Expected (home_goals, away_goals) for a matchup given drawn attack/defence offsets.

    λ_home = BASE_GOALS · exp(attack_home + defence_away [+ home_adv if host & non-neutral])
    λ_away = BASE_GOALS · exp(attack_away + defence_home)

    Host games (``neutral=False`` and ``home_is_host``) give the home side the advantage; everything
    else is neutral (no home edge). ``defence`` is a CONCESSION offset, so the opponent's defence is
    added to a team's attack with a sign such that lower defence => fewer opponent goals: here a
    BETTER defence is a NEGATIVE value, and it is ADDED to the opponent's scoring exponent so it
    reduces the opponent's λ.
    """
    adv = home_adv if (not neutral and home_is_host) else 0.0
    lam_home = BASE_GOALS * math.exp(attack[home] + defence[away] + adv)
    lam_away = BASE_GOALS * math.exp(attack[away] + defence[home])
    # Guard against pathological blow-ups from extreme strength draws.
    lam_home = min(lam_home, 12.0)
    lam_away = min(lam_away, 12.0)
    return lam_home, lam_away


def sample_scoreline(
    lam_home: float,
    lam_away: float,
    rng: np.random.Generator,
    *,
    rho: float = 0.0,
) -> tuple[int, int]:
    """Sample a concrete ``(home_goals, away_goals)`` from two (optionally DC-corrected) Poissons.

    With ``rho == 0`` this is plain independent Poisson. With ``rho != 0`` we apply a Dixon-Coles
    low-score correction by rejection on the four cells {(0,0),(0,1),(1,0),(1,1)} — keeping the
    sampler simple while nudging the draw/low-score frequencies the way DC intends. ``rho ≈ -0.13``
    (the project's fixed global ρ) slightly raises P(0-0)/P(1-1) and lowers P(1-0)/P(0-1).
    """
    if rho == 0.0:
        return int(rng.poisson(lam_home)), int(rng.poisson(lam_away))
    # Dixon-Coles tau factors for the four low-score cells.
    for _ in range(8):  # bounded rejection; falls through to plain Poisson if it never accepts
        h = int(rng.poisson(lam_home))
        a = int(rng.poisson(lam_away))
        tau = _dc_tau(h, a, lam_home, lam_away, rho)
        if tau >= 1.0 or rng.random() < tau:
            return h, a
    return int(rng.poisson(lam_home)), int(rng.poisson(lam_away))


def _dc_tau(h: int, a: int, lam: float, mu: float, rho: float) -> float:
    """Dixon-Coles τ correction factor for low scores (returns 1.0 outside the 4 corrected cells)."""
    if h == 0 and a == 0:
        return 1.0 - lam * mu * rho
    if h == 0 and a == 1:
        return 1.0 + lam * rho
    if h == 1 and a == 0:
        return 1.0 + mu * rho
    if h == 1 and a == 1:
        return 1.0 - rho
    return 1.0
