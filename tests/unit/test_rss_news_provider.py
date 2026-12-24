"""RSS news adapter tests with httpx.MockTransport and a recorded feed."""

import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from match_engine.adapters.news.rss import RssNewsProvider
from match_engine.domain.models import Fixture

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
FEED_XML = (FIXTURES / "news" / "team_feed.xml").read_bytes()
FIXTURE = Fixture(
    fixture_date=datetime(2026, 12, 26, tzinfo=UTC).date(),
    league_code="E0",
    home_team="Arsenal",
    away_team="Chelsea",
)
# Matches the recorded feed's Dec 21/22 items; Dec 1 is outside the 7-day window.
NOW = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)


def _provider(
    raw_dir: Path,
    handler: object,
    *,
    now: datetime = NOW,
    max_retries: int = 3,
    cache_ttl_seconds: float = 900.0,
    max_items_per_team: int = 6,
    sleep: object = None,
    random_uniform: object = None,
    now_fn: object = None,
) -> RssNewsProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    return RssNewsProvider(
        raw_dir=raw_dir,
        max_retries=max_retries,
        cache_ttl_seconds=cache_ttl_seconds,
        max_items_per_team=max_items_per_team,
        client=client,
        sleep=sleep if sleep is not None else (lambda _: None),  # type: ignore[arg-type]
        random_uniform=(
            random_uniform if random_uniform is not None else (lambda low, high: high)  # type: ignore[arg-type]
        ),
        now_timestamp=(
            now_fn if now_fn is not None else (lambda: now.timestamp())  # type: ignore[arg-type]
        ),
    )


def test_feed_url_quotes_team_and_lookback_window(tmp_path: Path) -> None:
    provider = _provider(tmp_path, lambda request: httpx.Response(200, content=FEED_XML))

    url = provider.feed_url_for("Arsenal")

    assert url == (
        "https://news.google.com/rss/search?q=%22Arsenal%22+football+when%3A7d"
        "&hl=en-US&gl=US&ceid=US:en"
    )


def test_fetch_parses_filters_sorts_and_cleans_items(tmp_path: Path) -> None:
    provider = _provider(tmp_path, lambda request: httpx.Response(200, content=FEED_XML))

    news = provider.fetch(FIXTURE)

    # One HTTP request per team (home + away), both answered with the same feed.
    assert len(news.home_items) == 2
    assert len(news.away_items) == 2
    first = news.home_items[0]
    assert first.title == "Manager backs young midfielder to start"
    assert first.url == "https://news.example.test/manager-backs-midfielder"
    assert first.source == "Example Sports"
    assert first.published_at == datetime(2026, 12, 22, 9, 0, tzinfo=UTC)
    assert first.summary == "No fresh injuries reported."
    second = news.home_items[1]
    assert second.title.startswith("Arsenal striker returns")
    assert second.summary == "The forward has recovered from a minor knock."
    assert all("Old pre-season story" not in item.title for item in news.home_items)


def test_fetch_caps_items_per_team(tmp_path: Path) -> None:
    provider = _provider(
        tmp_path,
        lambda request: httpx.Response(200, content=FEED_XML),
        max_items_per_team=1,
    )

    news = provider.fetch(FIXTURE)

    assert len(news.home_items) == 1
    assert news.home_items[0].published_at == datetime(2026, 12, 22, 9, 0, tzinfo=UTC)


def test_raw_feed_is_written_atomically_and_served_from_cache(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=FEED_XML)

    raw_dir = tmp_path / "news"
    provider = _provider(raw_dir, handler)

    first = provider.fetch(FIXTURE)
    url = provider.feed_url_for("Arsenal")
    cache_path = provider.cache_path_for(url)
    assert cache_path.parent == raw_dir
    assert cache_path.suffix == ".xml"
    assert cache_path.read_bytes() == FEED_XML
    assert not list(raw_dir.rglob("*.part"))
    # Freeze cache mtime at the fake clock so age is exactly zero.
    os.utime(cache_path, (NOW.timestamp(), NOW.timestamp()))
    # The away team's cache uses the same feed bytes; align its mtime too.
    away_path = provider.cache_path_for(provider.feed_url_for("Chelsea"))
    os.utime(away_path, (NOW.timestamp(), NOW.timestamp()))

    second = provider.fetch(FIXTURE)

    assert second == first
    assert calls == [url, provider.feed_url_for("Chelsea")]


def test_expired_cache_is_refetched(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=FEED_XML)

    provider = _provider(tmp_path / "news", handler)
    provider.fetch(FIXTURE)
    home_path = provider.cache_path_for(provider.feed_url_for("Arsenal"))
    old = NOW - timedelta(seconds=901)
    os.utime(home_path, (old.timestamp(), old.timestamp()))

    provider.fetch(FIXTURE)

    # Home cache expired -> refetched; away cache still fresh -> served cached.
    assert calls.count(provider.feed_url_for("Arsenal")) == 2
    assert calls.count(provider.feed_url_for("Chelsea")) == 1


def test_expired_cache_serves_stale_feed_when_refetch_fails(tmp_path: Path) -> None:
    fail = {"active": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if fail["active"]:
            return httpx.Response(503)
        return httpx.Response(200, content=FEED_XML)

    provider = _provider(tmp_path / "news", handler)
    first = provider.fetch(FIXTURE)
    for team in ("Arsenal", "Chelsea"):
        path = provider.cache_path_for(provider.feed_url_for(team))
        old = NOW - timedelta(seconds=901)
        os.utime(path, (old.timestamp(), old.timestamp()))
    fail["active"] = True

    news = provider.fetch(FIXTURE)

    assert news == first


def test_fetch_failure_without_cache_returns_empty_items(tmp_path: Path) -> None:
    provider = _provider(tmp_path / "news", lambda request: httpx.Response(503))

    news = provider.fetch(FIXTURE)

    assert news.home_items == ()
    assert news.away_items == ()


def test_non_retryable_http_failure_fails_fast_without_cache(tmp_path: Path) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(404)

    provider = _provider(tmp_path / "news", handler)

    news = provider.fetch(FIXTURE)

    assert news.home_items == ()
    assert news.away_items == ()
    assert calls["count"] == 2  # one attempt per team, no retries on 404


def test_transient_errors_are_retried_then_succeed(tmp_path: Path) -> None:
    home_url = _provider(tmp_path / "news", lambda request: httpx.Response(200)).feed_url_for(
        "Arsenal"
    )
    responses = iter(
        [
            httpx.Response(503),
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, content=FEED_XML),
        ]
    )
    calls: list[httpx.Request] = []
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if str(request.url) == home_url:
            return next(responses)
        return httpx.Response(200, content=FEED_XML)

    provider = _provider(
        tmp_path / "news",
        handler,
        max_retries=3,
        sleep=waits.append,
    )
    news = provider.fetch(FIXTURE)

    assert len(news.home_items) == 2
    assert len(news.away_items) == 2
    assert [str(request.url) for request in calls].count(home_url) == 3
    assert waits == [1.0, 0.0]


def test_transport_errors_are_retried(tmp_path: Path) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] <= 2:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, content=FEED_XML)

    provider = _provider(tmp_path / "news", handler, max_retries=3)

    news = provider.fetch(FIXTURE)

    assert len(news.home_items) == 2
    assert calls["count"] >= 3


def test_empty_or_html_payload_is_rejected_and_returns_empty(tmp_path: Path) -> None:
    html = b"<!DOCTYPE html><html><body>Blocked</body></html>"
    provider = _provider(tmp_path / "news", lambda request: httpx.Response(200, content=html))

    news = provider.fetch(FIXTURE)

    assert news.home_items == ()
    assert news.away_items == ()
    assert not list((tmp_path / "news").rglob("*.xml"))


def test_corrupt_xml_returns_empty_items(tmp_path: Path) -> None:
    provider = _provider(
        tmp_path / "news",
        lambda request: httpx.Response(200, content=b"<rss><channel>"),
    )

    news = provider.fetch(FIXTURE)

    assert news.home_items == ()


def test_zero_cache_ttl_refetches_every_time(tmp_path: Path) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(200, content=FEED_XML)

    provider = _provider(
        tmp_path / "news",
        handler,
        cache_ttl_seconds=0.0,
        now_fn=time.time,
    )
    provider.fetch(FIXTURE)
    provider.fetch(FIXTURE)

    assert calls["count"] == 4


@pytest.mark.parametrize("field", ["max_retries", "timeout_seconds", "backoff_base_seconds"])
def test_invalid_constructor_values_are_rejected(tmp_path: Path, field: str) -> None:
    kwargs: dict[str, object] = {"raw_dir": tmp_path}
    kwargs[field] = 0
    with pytest.raises(ValueError):
        RssNewsProvider(**kwargs)  # type: ignore[arg-type]


def test_provider_uses_fresh_cache_mtime_within_ttl(tmp_path: Path) -> None:
    # Sanity check that real-time cache writes + real clock stay fresh.
    provider = _provider(
        tmp_path / "news",
        lambda request: httpx.Response(200, content=FEED_XML),
        now_fn=time.time,
    )
    provider.fetch(FIXTURE)
    path = provider.cache_path_for(provider.feed_url_for("Arsenal"))
    age = time.time() - path.stat().st_mtime
    assert age < 60.0
