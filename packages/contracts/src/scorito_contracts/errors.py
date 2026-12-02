"""Typed exception hierarchy. No silent failures — raise these at boundaries."""

from __future__ import annotations


class ScoritoError(Exception):
    """Base for all project errors."""


class ConfigError(ScoritoError):
    """Malformed or missing configuration (scoring_rules.yaml, settings, ...)."""


class RuleNotVerifiedError(ScoritoError):
    """The optimizer was asked to run (strict) on a scoring value still flagged provisional."""

    def __init__(self, provisional_paths: list[str]) -> None:
        self.provisional_paths = provisional_paths
        joined = ", ".join(provisional_paths)
        super().__init__(
            f"Objective depends on {len(provisional_paths)} provisional scoring value(s): {joined}. "
            "Verify them in config/scoring_rules.yaml (source: verified) or run without --strict-rules."
        )


class UnknownRulePathError(ScoritoError):
    """A caller referenced a scoring path not in KNOWN_RULE_PATHS (typo guard)."""


class CrosswalkError(ScoritoError):
    """A team or player name could not be resolved to a canonical reference."""


class TeamResolutionError(CrosswalkError):
    pass


class PlayerResolutionError(CrosswalkError):
    pass


class DataError(ScoritoError):
    """Ingest/IO problems."""


class NetworkDisabledError(DataError):
    """A loader tried to hit the network in an offline/test context."""


class CacheMissError(DataError):
    pass


class OddsBudgetExceededError(DataError):
    """A request would exceed the configured Odds API credit budget."""


class UpstreamSchemaError(DataError):
    """An upstream source returned a shape we didn't expect."""


class ModelError(ScoritoError):
    """Match-model / inversion failures."""


class InversionError(ModelError):
    """Could not solve (lambda, mu) reproducing the de-vigged market within tolerance."""
