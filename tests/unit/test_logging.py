"""Logging setup smoke tests."""

import pytest

from match_engine.logging_setup import configure_logging, get_logger


def test_console_logging_emits_the_event(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json_output=False)
    get_logger("test").info("pipeline_started", league="E0")

    captured = capsys.readouterr().out
    assert "pipeline_started" in captured
    assert "E0" in captured


def test_json_logging_emits_parseable_object(capsys: pytest.CaptureFixture[str]) -> None:
    import json

    configure_logging(level="INFO", json_output=True)
    get_logger("test").info("pipeline_started", league="E0")

    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["event"] == "pipeline_started"
    assert payload["league"] == "E0"
    assert payload["level"] == "info"


def test_level_filtering_and_unknown_level(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="WARNING", json_output=True)
    logger = get_logger("test")
    logger.info("should_not_appear")
    logger.warning("should_appear")

    captured = capsys.readouterr().out
    assert "should_not_appear" not in captured
    assert "should_appear" in captured

    # Unknown level names fall back to INFO instead of crashing startup.
    configure_logging(level="NOT-A-LEVEL", json_output=True)
    get_logger("test").info("fallback_works")
    assert "fallback_works" in capsys.readouterr().out
