"""football-data.co.uk raw file source adapter.

Implements the ``RawDataSource`` port with three resumability guarantees:

- a completed raw file on disk is an offline cache and is never re-downloaded
  unless ``force=True``;
- downloads land in a temporary ``.part`` file and are atomically renamed, so
  an interrupted download can never masquerade as a complete file;
- transient failures (timeouts, connection errors, 429, 5xx) are retried with
  exponential backoff and full jitter; other 4xx responses fail fast.
"""

import os
import random
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from match_engine.application.dtos import RawDownload
from match_engine.application.errors import SourceError
from match_engine.domain.models import League, Season
from match_engine.logging_setup import get_logger

USER_AGENT = "match-engine/0.1 (learning project; football-data.co.uk CSV client)"
MAX_BACKOFF_SECONDS = 60.0
_HTML_PREFIXES = (b"<!doctype html", b"<html")


class FootballDataSource:
    """Download and cache raw CSVs from football-data.co.uk."""

    def __init__(
        self,
        *,
        base_url: str,
        raw_dir: Path,
        timeout_seconds: float = 30.0,
        max_retries: int = 4,
        backoff_base_seconds: float = 1.0,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        random_uniform: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if backoff_base_seconds <= 0:
            raise ValueError("backoff_base_seconds must be positive")
        self._base_url = base_url.rstrip("/")
        self._raw_dir = raw_dir
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._client = client
        self._sleep = sleep
        self._random_uniform = random_uniform
        self._logger = get_logger(__name__)

    def url_for(self, league: League, season: Season) -> str:
        return f"{self._base_url}/{season.code}/{league.code}.csv"

    def raw_path_for(self, league: League, season: Season) -> Path:
        """Location of the cached raw file for a league-season."""
        return self._raw_dir / league.code / f"{season.code}.csv"

    def fetch(self, league: League, season: Season, *, force: bool = False) -> RawDownload:
        url = self.url_for(league, season)
        path = self.raw_path_for(league, season)

        if not force:
            cached = self._read_cache(path)
            if cached is not None:
                return RawDownload(url=url, content=cached, raw_path=str(path), from_cache=True)

        content = self._download(url)
        _validate_payload(content, url)
        self._write_atomic(path, content)
        return RawDownload(url=url, content=content, raw_path=str(path), from_cache=False)

    def _read_cache(self, path: Path) -> bytes | None:
        if not path.exists():
            return None
        if path.stat().st_size == 0:
            # A zero-byte leftover is not a usable cache entry; drop and refetch.
            path.unlink()
            return None
        return path.read_bytes()

    def _download(self, url: str) -> bytes:
        if self._client is not None:
            return self._download_with_retries(self._client, url)
        timeout = httpx.Timeout(self._timeout_seconds)
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            return self._download_with_retries(client, url)

    def _download_with_retries(self, client: httpx.Client, url: str) -> bytes:
        last_error = "unknown error"
        for attempt in range(1, self._max_retries + 1):
            retry_after: float | None = None
            try:
                response = client.get(url)
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                status = response.status_code
                if status == 200:
                    return response.content
                if status != 429 and not 500 <= status < 600:
                    # Other 4xx (or unexpected 3xx with redirects followed):
                    # retrying will not help, so fail fast.
                    raise SourceError(f"HTTP {status} for {url} (not retryable)")
                last_error = f"HTTP {status}"
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))

            if attempt >= self._max_retries:
                break
            delay = self._retry_delay(attempt, retry_after)
            self._logger.warning(
                "source_retry",
                url=url,
                attempt=attempt,
                max_attempts=self._max_retries,
                error=last_error,
                wait_seconds=round(delay, 3),
            )
            self._sleep(delay)

        raise SourceError(
            f"failed to download {url} after {self._max_retries} attempts: {last_error}"
        )

    def _retry_delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, MAX_BACKOFF_SECONDS)
        cap = min(
            MAX_BACKOFF_SECONDS,
            self._backoff_base_seconds * (2 ** (attempt - 1)),
        )
        # Full jitter: uniform in [0, cap], so concurrent clients don't retry in lockstep.
        return self._random_uniform(0.0, cap)

    def _write_atomic(self, path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(path.name + ".part")
        try:
            temp_path.write_bytes(content)
            os.replace(temp_path, path)
        finally:
            if temp_path.exists():
                temp_path.unlink()


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def _validate_payload(content: bytes, url: str) -> None:
    if not content.strip():
        raise SourceError(f"empty response for {url}")
    head = content.lstrip()[:64].lower()
    if head.startswith(_HTML_PREFIXES):
        # football-data.co.uk can answer with an HTML error page and HTTP 200.
        raise SourceError(f"unexpected HTML response for {url}")
