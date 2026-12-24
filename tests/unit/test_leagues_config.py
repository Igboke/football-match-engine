"""League/season YAML configuration loader."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from match_engine.config.leagues import load_leagues_config

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config" / "leagues.yaml"

VALID = {
    "source": {
        "base_url": "https://example.test/mmz4281",
        "timeout_seconds": 10,
        "max_retries": 3,
        "backoff_base_seconds": 0.5,
    },
    "odds": {"primary_bookmaker": "B365", "average": "Avg"},
    "leagues": [{"code": "E0", "name": "Premier League", "country": "England"}],
    "seasons": [{"label": "2024/25", "code": "2425"}],
}


def _write(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "leagues.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_repository_config_is_valid_and_covers_five_leagues_ten_seasons() -> None:
    config = load_leagues_config(REPO_CONFIG)

    assert [league.code for league in config.leagues] == ["E0", "SP1", "I1", "D1", "F1"]
    assert len(config.seasons) == 10
    assert config.seasons[0].label == "2016/17"
    assert config.seasons[0].code == "1617"
    assert config.seasons[-1].label == "2025/26"
    assert config.seasons[-1].code == "2526"
    assert config.odds.primary_bookmaker == "B365"
    assert config.odds.average == "Avg"
    assert config.source.base_url.startswith("https://www.football-data.co.uk")
    assert config.source.max_retries >= 2


def test_valid_file_is_converted_to_plain_dataclasses(tmp_path: Path) -> None:
    config = load_leagues_config(_write(tmp_path, VALID))

    assert config.leagues[0].code == "E0"
    assert config.seasons[0].code == "2425"
    assert config.source.timeout_seconds == 10.0
    assert config.source.max_retries == 3


def test_duplicate_league_codes_are_rejected(tmp_path: Path) -> None:
    data = {**VALID, "leagues": [VALID["leagues"][0], VALID["leagues"][0]]}

    with pytest.raises(ValidationError, match="duplicate league codes"):
        load_leagues_config(_write(tmp_path, data))


def test_duplicate_season_codes_and_bad_season_code_rejected(tmp_path: Path) -> None:
    duplicate = {
        **VALID,
        "seasons": [
            {"label": "2024/25", "code": "2425"},
            {"label": "2025/26", "code": "2425"},
        ],
    }
    with pytest.raises(ValidationError, match="duplicate season codes"):
        load_leagues_config(_write(tmp_path, duplicate))

    bad_code = {**VALID, "seasons": [{"label": "2024/25", "code": "24-25"}]}
    with pytest.raises(ValidationError):
        load_leagues_config(_write(tmp_path, bad_code))


def test_unknown_keys_and_missing_sections_are_rejected(tmp_path: Path) -> None:
    extra = {**VALID, "surprise": True}
    with pytest.raises(ValidationError):
        load_leagues_config(_write(tmp_path, extra))

    without_odds = {key: value for key, value in VALID.items() if key != "odds"}
    with pytest.raises(ValidationError):
        load_leagues_config(_write(tmp_path, without_odds))


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_leagues_config(tmp_path / "nope.yaml")
