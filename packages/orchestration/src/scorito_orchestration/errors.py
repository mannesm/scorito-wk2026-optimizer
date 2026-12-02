"""Orchestration errors."""

from __future__ import annotations

from scorito_contracts import ScoritoError


class OrchestrationError(ScoritoError):
    """Pipeline wiring / orchestration failure."""


class OddsJoinError(OrchestrationError):
    """An odds snapshot could not be joined to a fixture match."""


class PipelineError(OrchestrationError):
    """The build-entry pipeline failed."""


class ReproduceError(OrchestrationError):
    """A reproducibility snapshot could not be written or re-verified."""


class ContrarianError(OrchestrationError):
    """The opt-in additional-entry contrarian joint-optimizer path failed to wire/build."""
