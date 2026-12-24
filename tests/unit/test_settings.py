"""Typed settings: defaults and environment overrides."""

from pathlib import Path

import pytest

from match_engine.config.settings import Settings


def test_defaults_point_at_repo_relative_directories() -> None:
    settings = Settings(_env_file=None)

    assert settings.data_dir == Path("data")
    assert settings.raw_dir == Path("data/raw")
    assert settings.db_path == Path("data/match_engine.db")
    assert settings.leagues_config_path == Path("config/leagues.yaml")
    assert settings.log_level == "INFO"
    assert settings.log_json is False
    assert settings.gemini_api_key is None


def test_environment_variables_override_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "custom-data"
    monkeypatch.setenv("MATCH_ENGINE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MATCH_ENGINE_LOG_LEVEL", "debug")
    monkeypatch.setenv("MATCH_ENGINE_LOG_JSON", "true")
    monkeypatch.setenv("MATCH_ENGINE_GEMINI_API_KEY", "test-key")

    settings = Settings(_env_file=None)

    assert settings.data_dir == data_dir
    assert settings.raw_dir == data_dir / "raw"
    assert settings.db_path == data_dir / "match_engine.db"
    assert settings.log_level == "debug"
    assert settings.log_json is True
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "test-key"
