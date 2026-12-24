"""Structured logging adapter for the ``OperationalLogger`` port."""

from match_engine.logging_setup import get_logger


class StructlogLogger:
    """Emit application warnings through the configured structlog logger."""

    def __init__(self) -> None:
        self._logger = get_logger(__name__)

    def warning(self, event: str, **fields: object) -> None:
        self._logger.warning(event, **fields)
