"""RSS-backed ``NewsProvider`` adapter (Google News search by team).

Design choices mirror the Phase 1 raw source: timeout, retries with exponential
backoff and full jitter on transport/429/5xx, fail-fast on other 4xx, validate
empty/HTML payloads, and write files atomically (``.part`` -> ``os.replace``).

Unlike historical CSV files, news has a short shelf life, so the raw feed cache
uses a TTL (default 15 minutes). An expired cache is refetched; if the refetch
fails, the stale file is served with a warning. Missing news returns empty
tuples rather than failing the research use case.
"""

import hashlib
import html
import os
import random
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import feedparser
import httpx

from match_engine.application.dtos import FixtureNews
from match_engine.application.errors import SourceError
from match_engine.domain.models import Fixture, NewsItem
from match_engine.logging_setup import get_logger

DEFAULT_FEED_URL_TEMPLATE = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
USER_AGENT = "match-engine/0.1 (learning project; RSS news client)"
MAX_BACKOFF_SECONDS = 60.0
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class RssNewsProvider:
    """Fetch and parse recent team news from configurable RSS search feeds."""

    def __init__(
        self,
        *,
        raw_dir: Path,
        feed_url_template: str = DEFAULT_FEED_URL_TEMPLATE,
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        cache_ttl_seconds: float = 900.0,
        max_items_per_team: int = 6,
        lookback_days: int = 7,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        random_uniform: Callable[[float, float], float] = random.uniform,
        now_timestamp: Callable[[], float] = time.time,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if backoff_base_seconds <= 0:
            raise ValueError("backoff_base_seconds must be positive")
        if cache_ttl_seconds < 0:
            raise ValueError("cache_ttl_seconds must be non-negative")
        if max_items_per_team < 1:
            raise ValueError("max_items_per_team must be at least 1")
        if lookback_days < 1:
            raise ValueError("lookback_days must be at least 1")
        self._raw_dir = raw_dir
        self._feed_url_template = feed_url_template
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._cache_ttl_seconds = cache_ttl_seconds
        self._max_items_per_team = max_items_per_team
        self._lookback_days = lookback_days
        self._client = client
        self._sleep = sleep
        self._random_uniform = random_uniform
        self._now_timestamp = now_timestamp
        self._logger = get_logger(__name__)

    def feed_url_for(self, team: str) -> str:
        """Return the search RSS URL for one team."""
        query = quote_plus(f'"{team}" football when:{self._lookback_days}d')
        return self._feed_url_template.format(query=query)

    def cache_path_for(self, url: str) -> Path:
        """Location of the raw XML feed cached by URL hash."""
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self._raw_dir / f"{digest}.xml"

    def fetch(self, fixture: Fixture) -> FixtureNews:
        """Return recent news for both teams; failures yield empty tuples."""
        return FixtureNews(
            home_items=self._fetch_team(fixture.home_team),
            away_items=self._fetch_team(fixture.away_team),
        )

    def _fetch_team(self, team: str) -> tuple[NewsItem, ...]:
        url = self.feed_url_for(team)
        content = self._get_feed(url, team=team)
        if content is None:
            return ()
        try:
            parsed = feedparser.parse(content)
            entries = list(parsed.get("entries", ()))
        except Exception as exc:  # noqa: BLE001 - malformed feed must not crash research
            self._logger.warning(
                "news_parse_failed",
                team=team,
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )
            return ()
        feed_source = ""
        feed = parsed.get("feed")
        if isinstance(feed, Mapping):
            feed_source = str(feed.get("title") or "").strip()
        now = datetime.fromtimestamp(self._now_timestamp(), tz=UTC)
        cutoff = now - timedelta(days=self._lookback_days)
        items: list[NewsItem] = []
        for entry in entries:
            item = _entry_to_item(entry, team=team, fallback_source=feed_source)
            if item is None:
                continue
            if item.published_at is not None and item.published_at < cutoff:
                continue
            items.append(item)
        items.sort(key=_news_sort_key)
        return tuple(items[: self._max_items_per_team])

    def _get_feed(self, url: str, *, team: str) -> bytes | None:
        path = self.cache_path_for(url)
        cached = self._read_cache(path)
        if cached is not None:
            age = self._now_timestamp() - path.stat().st_mtime
            if age <= self._cache_ttl_seconds:
                return cached
        try:
            content = self._download(url)
            _validate_payload(content, url)
        except SourceError as exc:
            if cached is not None:
                self._logger.warning(
                    "news_cache_stale_fallback",
                    team=team,
                    url=url,
                    error=str(exc)[:200],
                )
                return cached
            self._logger.warning(
                "news_fetch_failed",
                team=team,
                url=url,
                error=str(exc)[:200],
            )
            return None
        self._write_atomic(path, content)
        return content

    def _read_cache(self, path: Path) -> bytes | None:
        if not path.exists():
            return None
        if path.stat().st_size == 0:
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
                response = client.get(url, headers={"User-Agent": USER_AGENT})
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                status = response.status_code
                if status == 200:
                    return response.content
                if status != 429 and not 500 <= status < 600:
                    raise SourceError(f"HTTP {status} for {url} (not retryable)")
                last_error = f"HTTP {status}"
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            if attempt >= self._max_retries:
                break
            delay = self._retry_delay(attempt, retry_after)
            self._logger.warning(
                "news_fetch_retry",
                url=url,
                attempt=attempt,
                max_attempts=self._max_retries,
                error=last_error,
                wait_seconds=round(delay, 3),
            )
            self._sleep(delay)
        raise SourceError(f"failed to fetch {url} after {self._max_retries} attempts: {last_error}")

    def _retry_delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, MAX_BACKOFF_SECONDS)
        cap = min(MAX_BACKOFF_SECONDS, self._backoff_base_seconds * (2 ** (attempt - 1)))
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


def _entry_to_item(
    entry: Any,
    *,
    team: str,
    fallback_source: str,
) -> NewsItem | None:
    if not isinstance(entry, Mapping):
        return None
    title = str(entry.get("title") or "").strip()
    link = str(entry.get("link") or "").strip()
    if not title or not link:
        return None
    raw_source = entry.get("source")
    if isinstance(raw_source, Mapping):
        source = str(raw_source.get("title") or "").strip()
    elif isinstance(raw_source, str):
        source = raw_source.strip()
    else:
        source = ""
    if not source:
        source = fallback_source or f"Google News ({team})"
    published = _entry_published_at(entry)
    summary = _clean_summary(str(entry.get("summary") or ""))
    try:
        return NewsItem(
            title=title,
            url=link,
            source=source,
            published_at=published,
            summary=summary,
        )
    except Exception:  # noqa: BLE001 - skip malformed feed entries, keep the rest
        return None


def _entry_published_at(entry: Mapping[str, Any]) -> datetime | None:
    for key in ("published_parsed", "updated_parsed"):
        value = entry.get(key)
        if value is None:
            continue
        try:
            year, month, day, hour, minute, second = (int(part) for part in value[:6])
            return datetime(year, month, day, hour, minute, second, tzinfo=UTC)
        except (TypeError, ValueError):
            continue
    return None


def _clean_summary(value: str) -> str:
    without_tags = _HTML_TAG_RE.sub(" ", value)
    unescaped = html.unescape(without_tags)
    return " ".join(unescaped.split())[:500]


def _news_sort_key(item: NewsItem) -> tuple[int, float, str]:
    if item.published_at is None:
        return (1, 0.0, item.url)
    return (0, -item.published_at.timestamp(), item.url)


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
    if head.startswith((b"<!doctype html", b"<html")):
        raise SourceError(f"unexpected HTML response for {url}")
