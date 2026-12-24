"""Structured logging setup (structlog)."""

import logging

import structlog

_LEVELS: dict[str, int] = logging.getLevelNamesMapping()


def configure_logging(level: str = "INFO", *, json_output: bool = False) -> None:
    """Configure structlog for console (default) or JSON output.

    Unknown level names fall back to INFO rather than crashing startup.
    """
    resolved_level = _LEVELS.get(level.upper(), logging.INFO)
    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer() if json_output else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(resolved_level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> structlog.typing.FilteringBoundLogger:
    """Return a bound logger for ``name``."""
    logger: structlog.typing.FilteringBoundLogger = structlog.get_logger(name).bind()
    return logger
