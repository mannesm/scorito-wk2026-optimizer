"""Project settings (pydantic-settings) + repo path discovery."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigError


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from `start` (or this file) until we find config/scoring_rules.yaml."""
    here = (start or Path(__file__)).resolve()
    for parent in [here, *here.parents]:
        if (parent / "config" / "scoring_rules.yaml").exists():
            return parent
    raise ConfigError("Could not locate repo root (config/scoring_rules.yaml not found upwards).")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_file_encoding="utf-8")

    # --- data APIs ---
    odds_api_key: str = ""
    api_football_key: str = ""
    kaggle_username: str = ""
    kaggle_key: str = ""

    # --- runtime LLM (OpenRouter, cheap models) ---
    llm_api_key: str = ""
    llm_base_url: str = "https://openrouter.ai/api"
    llm_provider_name: str = "openrouter"
    llm_default_headers: dict[str, str] = {}
    # CHEAP profile default (ADR-0007). Env-overridable via LLM_MODEL. DeepSeek V3 chat is a few
    # cents per million tokens; the whole 48-team enrichment is well under a dollar.
    llm_model: str = "deepseek/deepseek-chat"

    # --- app ---
    environment: str = "development"
    odds_api_credit_budget: int = 18000

    @property
    def repo_root(self) -> Path:
        return find_repo_root()

    @property
    def config_dir(self) -> Path:
        return self.repo_root / "config"

    @property
    def data_dir(self) -> Path:
        return self.repo_root / "data"

    @property
    def static_dir(self) -> Path:
        return self.data_dir / "static"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def runs_dir(self) -> Path:
        return self.repo_root / "docs" / "runs"

    @property
    def scoring_rules_path(self) -> Path:
        return self.config_dir / "scoring_rules.yaml"


@lru_cache
def get_settings() -> Settings:
    try:
        env_file = find_repo_root() / ".env"
    except ConfigError:
        env_file = None
    # _env_file is a valid pydantic-settings runtime init kwarg, but it is absent from the
    # field-derived __init__ signature pyright sees (known stub gap), hence the call-arg ignore.
    return Settings(_env_file=env_file) if env_file else Settings()  # type: ignore[call-arg]
