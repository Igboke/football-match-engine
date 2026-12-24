"""System clock adapter: the production implementation of the Clock port."""

from datetime import UTC, datetime


class SystemClock:
    """Returns the real current time in UTC."""

    def now(self) -> datetime:
        return datetime.now(UTC)
