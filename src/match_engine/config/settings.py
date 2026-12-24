"""Application settings: the only place environment variables are read."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application configuration.

    Precedence: constructor arguments > ``MATCH_ENGINE_*`` environment variables
    > values in ``.env`` (if present) > defaults below.
    """

    model_config = SettingsConfigDict(
        env_prefix="MATCH_ENGINE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "local"
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")
    config_dir: Path = Path("config")

    log_level: str = "INFO"
    log_json: bool = False

    # Phase 4 — all optional so the system runs without an LLM key.
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    gemini_api_key: SecretStr | None = None

    @property
    def raw_dir(self) -> Path:
        """Directory holding untouched downloaded source files."""
        return self.data_dir / "raw"

    @property
    def db_path(self) -> Path:
        """Path to the canonical SQLite database."""
        return self.data_dir / "match_engine.db"

    @property
    def leagues_config_path(self) -> Path:
        """Path to the league/season YAML definition."""
        return self.config_dir / "leagues.yaml"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
