"""Loader for ``config/leagues.yaml``.

Pydantic validates the YAML, then we convert to plain dataclasses so the
application layer never depends on pydantic or yaml.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from match_engine.domain.models import League, Season


class _SourceYaml(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(min_length=1)
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=4, ge=1, le=10)
    backoff_base_seconds: float = Field(default=1.0, gt=0)


class _OddsYaml(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_bookmaker: str = Field(min_length=1)
    average: str = Field(min_length=1)


class _LeagueYaml(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1)
    name: str = Field(min_length=1)
    country: str = Field(min_length=1)


class _SeasonYaml(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    code: str = Field(pattern=r"^\d{4}$")


class _LeaguesYaml(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: _SourceYaml
    odds: _OddsYaml
    leagues: list[_LeagueYaml] = Field(min_length=1)
    seasons: list[_SeasonYaml] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique(self) -> "_LeaguesYaml":
        league_codes = [league.code for league in self.leagues]
        if len(set(league_codes)) != len(league_codes):
            raise ValueError("duplicate league codes in config")
        season_codes = [season.code for season in self.seasons]
        if len(set(season_codes)) != len(season_codes):
            raise ValueError("duplicate season codes in config")
        season_labels = [season.label for season in self.seasons]
        if len(set(season_labels)) != len(season_labels):
            raise ValueError("duplicate season labels in config")
        return self


@dataclass(frozen=True, slots=True)
class SourceSettings:
    """Connection settings for the raw data source."""

    base_url: str
    timeout_seconds: float
    max_retries: int
    backoff_base_seconds: float


@dataclass(frozen=True, slots=True)
class OddsSettings:
    """Which CSV odds columns to parse as primary and reference prices."""

    primary_bookmaker: str
    average: str


@dataclass(frozen=True, slots=True)
class LeaguesConfig:
    """Validated league/season configuration passed to use cases and adapters."""

    source: SourceSettings
    odds: OddsSettings
    leagues: tuple[League, ...]
    seasons: tuple[Season, ...]


def load_leagues_config(path: Path) -> LeaguesConfig:
    """Read, validate, and convert the league/season YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    parsed = _LeaguesYaml.model_validate(raw)
    return LeaguesConfig(
        source=SourceSettings(
            base_url=parsed.source.base_url,
            timeout_seconds=parsed.source.timeout_seconds,
            max_retries=parsed.source.max_retries,
            backoff_base_seconds=parsed.source.backoff_base_seconds,
        ),
        odds=OddsSettings(
            primary_bookmaker=parsed.odds.primary_bookmaker,
            average=parsed.odds.average,
        ),
        leagues=tuple(
            League(code=league.code, name=league.name, country=league.country)
            for league in parsed.leagues
        ),
        seasons=tuple(Season(label=season.label, code=season.code) for season in parsed.seasons),
    )
