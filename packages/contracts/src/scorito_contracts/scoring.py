"""The objective function as data.

`ScoringRules` is loaded from ``config/scoring_rules.yaml``. Every value carries a
provenance (`source`). The optimizer calls :meth:`ScoringRules.assert_verified` and, in
strict mode, refuses to run if any value the active objective depends on is ``provisional``.
This is the structural mitigation for risk R1 (ADR-0005).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .enums import Confidence, Phase, Position
from .errors import ConfigError, RuleNotVerifiedError, UnknownRulePathError


class RuleValue(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: float
    source: Confidence = Confidence.PROVISIONAL
    note: str = ""

    @classmethod
    def coerce(cls, raw: Any, default_source: Confidence) -> RuleValue:
        """Accept either a scalar (uses default_source) or a {value, source, note} mapping."""
        if isinstance(raw, RuleValue):
            return raw
        if isinstance(raw, dict):
            src = raw.get("source", default_source)
            return cls(value=float(raw["value"]), source=Confidence(src), note=raw.get("note", ""))
        return cls(value=float(raw), source=default_source)


class MatchPhasePoints(BaseModel):
    model_config = ConfigDict(frozen=True)

    exact: RuleValue
    toto: RuleValue


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


class ScoringRules(BaseModel):
    """The full Scorito scoring objective. Frozen; load via :meth:`from_yaml`."""

    model_config = ConfigDict(frozen=True)

    match: dict[Phase, MatchPhasePoints]
    exact_and_toto_stack: RuleValue  # 1.0 = additive, 0.0 = take the higher
    closeness_tier: RuleValue | None = None
    goal_difference_bonus: RuleValue | None = None

    standings_per_position: RuleValue
    standings_max_per_group: int = 100
    standings_tiebreakers: tuple[str, ...] = ()

    topscorer_counts: dict[Phase, RuleValue]
    topscorer_per_goal: dict[Phase, dict[Position, RuleValue]]
    scoring_goals_only: RuleValue

    champion_bonus: RuleValue
    progression_bonus: dict[Phase, RuleValue] | None = None

    deadlines: dict[Phase, str] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)

    # ---- loading -------------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path) -> ScoringRules:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"scoring_rules.yaml not found at {p}")
        try:
            raw = yaml.safe_load(p.read_text())
        except yaml.YAMLError as e:  # pragma: no cover - defensive
            raise ConfigError(f"scoring_rules.yaml is not valid YAML: {e}") from e
        return cls.from_mapping(raw)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> ScoringRules:
        default_source = Confidence(raw.get("meta", {}).get("source", Confidence.PROVISIONAL))
        rv = lambda x: RuleValue.coerce(x, default_source)  # noqa: E731

        match = {
            Phase(k): MatchPhasePoints(exact=rv(v["exact"]), toto=rv(v["toto"]))
            for k, v in raw["match"].items()
        }
        counts = {Phase(k): rv(v) for k, v in raw["topscorers"]["counts"].items()}
        per_goal = {
            Phase(k): {Position(pos): rv(val) for pos, val in goals.items()}
            for k, goals in raw["topscorers"]["per_goal"].items()
        }
        standings = raw["standings"]
        prog = raw.get("progression_bonus")
        return cls(
            match=match,
            exact_and_toto_stack=rv(raw["stacking"]["exact_and_toto_stack"]),
            closeness_tier=(rv(raw["closeness_tier"]) if raw.get("closeness_tier") else None),
            goal_difference_bonus=(
                rv(raw["goal_difference_bonus"]) if raw.get("goal_difference_bonus") else None
            ),
            standings_per_position=rv(standings["per_position"]),
            standings_max_per_group=int(standings.get("max_per_group", 100)),
            standings_tiebreakers=tuple(standings.get("tiebreakers", ())),
            topscorer_counts=counts,
            topscorer_per_goal=per_goal,
            scoring_goals_only=rv(raw["topscorers"]["scoring_goals_only"]),
            champion_bonus=rv(raw["champion_bonus"]),
            progression_bonus=({Phase(k): rv(v) for k, v in prog.items()} if prog else None),
            deadlines={Phase(k): str(v) for k, v in raw.get("deadlines", {}).items()},
            meta=raw.get("meta", {}),
        )

    # ---- accessors -----------------------------------------------------------

    def exact_points(self, phase: Phase) -> float:
        return self.match[phase].exact.value

    def toto_points(self, phase: Phase) -> float:
        return self.match[phase].toto.value

    def per_goal_points(self, phase: Phase, position: Position) -> float:
        return self.topscorer_per_goal[phase][position].value

    def topscorer_count(self, phase: Phase) -> int:
        return int(self.topscorer_counts[phase].value)

    # ---- the scoring primitive (rule-agnostic) -------------------------------

    def points_for_match(
        self, phase: Phase, pred_h: int, pred_a: int, act_h: int, act_a: int
    ) -> float:
        """Points a match prediction earns. Honors the stacking + closeness flags."""
        mp = self.match[phase]
        is_exact = pred_h == act_h and pred_a == act_a
        is_toto = _sign(pred_h - pred_a) == _sign(act_h - act_a)
        if self.exact_and_toto_stack.value >= 1.0:  # additive
            pts = (mp.toto.value if is_toto else 0.0) + (mp.exact.value if is_exact else 0.0)
        else:  # take the higher (verified WK2026 behaviour)
            pts = mp.exact.value if is_exact else (mp.toto.value if is_toto else 0.0)
        if (not is_exact) and self.closeness_tier is not None:
            # a partial-credit "close score" tier, if a future edition has one
            gd_ok = (pred_h - pred_a) == (act_h - act_a)
            if is_toto and gd_ok:
                pts = max(pts, self.closeness_tier.value)
        return pts

    # ---- the provisional gate ------------------------------------------------

    def rule_value_at(self, path: str) -> RuleValue:
        """Resolve a dotted KNOWN_RULE_PATHS path to its RuleValue."""
        if path not in KNOWN_RULE_PATHS:
            raise UnknownRulePathError(f"Unknown rule path: {path!r}")
        parts = path.split(".")
        if parts[0] == "match":  # match.<PHASE>.<exact|toto>
            mp = self.match[Phase(parts[1])]
            return mp.exact if parts[2] == "exact" else mp.toto
        if parts[0] == "topscorers":  # topscorers.<PHASE>.count | topscorers.<PHASE>.per_goal.<POS>
            phase = Phase(parts[1])
            if parts[2] == "count":
                return self.topscorer_counts[phase]
            return self.topscorer_per_goal[phase][Position(parts[3])]
        if path == "standings.per_position":
            return self.standings_per_position
        if path == "champion_bonus":
            return self.champion_bonus
        if path == "stacking.exact_and_toto_stack":
            return self.exact_and_toto_stack
        if path == "scoring_goals_only":
            return self.scoring_goals_only
        raise UnknownRulePathError(f"Unhandled rule path: {path!r}")  # pragma: no cover

    def provisional_fields(self, used: set[str]) -> list[str]:
        out = [p for p in sorted(used) if self.rule_value_at(p).source != Confidence.VERIFIED]
        return out

    def assert_verified(self, used: set[str], strict: bool = True) -> list[str]:
        """Return the provisional paths among `used`; raise in strict mode if any."""
        provisional = self.provisional_fields(used)
        if provisional and strict:
            raise RuleNotVerifiedError(provisional)
        return provisional


def _all_known_paths() -> frozenset[str]:
    paths: set[str] = {
        "standings.per_position",
        "champion_bonus",
        "stacking.exact_and_toto_stack",
        "scoring_goals_only",
    }
    for phase in Phase:
        paths.add(f"match.{phase.value}.exact")
        paths.add(f"match.{phase.value}.toto")
        paths.add(f"topscorers.{phase.value}.count")
        for pos in Position:
            paths.add(f"topscorers.{phase.value}.per_goal.{pos.value}")
    return frozenset(paths)


KNOWN_RULE_PATHS: frozenset[str] = _all_known_paths()
