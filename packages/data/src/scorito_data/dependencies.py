"""Shared dependencies: settings access, structlog logger, network kill-switch.

We reuse scorito_contracts.get_settings() (the workspace-wide Settings) rather than defining a
parallel BaseSettings, so cache_dir / static_dir / config_dir / odds_api_key / odds_api_credit_budget
all come from one source. NETWORK_DISABLED is read from the environment directly (test/offline
kill-switch) so tests can flip it without mutating the lru_cache'd Settings.
"""

from __future__ import annotations

import os
from functools import lru_cache

import structlog
from scorito_contracts import Settings, get_settings

log = structlog.get_logger("scorito_data")


def settings() -> Settings:
    """The workspace Settings (lru_cache'd in contracts)."""
    return get_settings()


@lru_cache
def _configure_structlog() -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
    )


def get_logger(name: str = "scorito_data") -> structlog.stdlib.BoundLogger:
    _configure_structlog()
    return structlog.get_logger(name)


def network_disabled() -> bool:
    """True when NETWORK_DISABLED is set truthy in the environment (test/offline kill-switch)."""
    return os.environ.get("NETWORK_DISABLED", "").strip().lower() in {"1", "true", "yes", "on"}
