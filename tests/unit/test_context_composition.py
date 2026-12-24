"""Composition-root tests for provider selection and context cache wiring."""

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from pydantic import SecretStr

from match_engine.adapters.llm.fallback import FallbackContextScorer
from match_engine.adapters.llm.null import NullContextScorer
from match_engine.adapters.persistence.sqlite import (
    SqliteContextSignalRepository,
    SqliteMatchRepository,
    SqlitePredictionRepository,
)
from match_engine.application.dtos import FixtureNews
from match_engine.application.errors import UnknownLlmProviderError
from match_engine.composition import (
    build_context_scorer,
    build_context_signal_repository,
    build_prediction_repository,
)
from match_engine.config.settings import Settings
from match_engine.domain.models import Fixture

FIXTURE = Fixture(
    fixture_date=date(2026, 12, 26),
    league_code="E0",
    home_team="Arsenal",
    away_team="Chelsea",
)


def test_build_context_scorer_selects_null_when_provider_disabled() -> None:
    for provider in ("none", "null", " NONE "):
        settings = Settings(
            _env_file=None,
            llm_provider=provider,
            gemini_api_key=None,
        )

        scorer = build_context_scorer(settings)

        assert isinstance(scorer, NullContextScorer)


def test_build_context_scorer_selects_null_when_gemini_key_missing() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key=None,
    )

    scorer = build_context_scorer(settings)

    assert isinstance(scorer, NullContextScorer)
    signal = scorer.score(
        FIXTURE,
        FixtureNews(home_items=(), away_items=()),
        content_hash="a" * 64,
    )
    assert signal.source == "null"
    assert signal.home_score == 0
    assert signal.away_score == 0
    assert signal.reasoning == "llm_unavailable"


def test_build_context_scorer_wraps_gemini_in_fallback() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key=SecretStr("test-key"),
        llm_model="gemini-test-model",
    )

    scorer = build_context_scorer(settings)

    assert isinstance(scorer, FallbackContextScorer)


def test_build_context_scorer_rejects_unknown_provider() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="mystery-vendor",
        gemini_api_key=SecretStr("test-key"),
    )

    with pytest.raises(UnknownLlmProviderError, match="mystery-vendor"):
        build_context_scorer(settings)


def test_default_model_setting_is_pinned() -> None:
    settings = Settings(_env_file=None)

    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-2.5-flash"
    assert settings.gemini_api_key is None


def test_build_context_signal_repository_migrates_to_v4(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")

    repository = build_context_signal_repository(settings)

    assert isinstance(repository, SqliteContextSignalRepository)
    assert SqliteMatchRepository(settings.db_path).schema_version() == 4
    assert repository.get("a" * 64) is None


def test_clock_bound_metadata_is_timezone_aware() -> None:
    scorer = build_context_scorer(Settings(_env_file=None, llm_provider="none"))
    signal = scorer.score(
        FIXTURE,
        FixtureNews(home_items=(), away_items=()),
        content_hash="b" * 64,
    )

    assert signal.created_at.tzinfo is not None
    assert signal.created_at.utcoffset() is not None
    assert signal.content_hash == "b" * 64
    assert abs((datetime.now(UTC) - signal.created_at).total_seconds()) < 60


def test_build_prediction_repository_migrates_to_v4(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")

    repository = build_prediction_repository(settings)

    assert isinstance(repository, SqlitePredictionRepository)
    assert SqliteMatchRepository(settings.db_path).schema_version() == 4


def test_build_backtest_use_case_and_resolve_config(tmp_path: Path) -> None:
    from match_engine.application.errors import SelectionError
    from match_engine.application.use_cases.backtest import BacktestPolicy, BacktestUseCase
    from match_engine.composition import (
        build_backtest_use_case,
        build_context,
        resolve_backtest_config,
    )

    config_dir = Path(__file__).resolve().parents[2] / "config"
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        config_dir=config_dir,
    )
    context = build_context(settings)

    use_case = build_backtest_use_case(context)
    assert isinstance(use_case, BacktestUseCase)
    assert SqliteMatchRepository(settings.db_path).schema_version() == 4

    resolved = resolve_backtest_config(
        context,
        league_codes=(" E0 ", "E0", ""),
        season_inputs=("2324", "2024/25", "2324"),
        policy=BacktestPolicy.VALUE,
    )
    assert resolved.league_codes == ("E0",)
    assert resolved.season_labels == ("2023/24", "2024/25")
    assert resolved.policy is BacktestPolicy.VALUE

    with pytest.raises(SelectionError, match="unknown season"):
        resolve_backtest_config(context, season_inputs=("1999/00",))
