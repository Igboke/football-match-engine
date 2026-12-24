"""Source adapter tests using httpx.MockTransport (no real network)."""

from pathlib import Path

import httpx
import pytest

from match_engine.adapters.ingest.football_data import FootballDataSource
from match_engine.application.errors import SourceError
from match_engine.domain.models import League, Season

LEAGUE = League(code="E0", name="English Premier League", country="England")
SEASON = Season(label="2023/24", code="2324")


def _source(
    raw_dir: Path,
    handler: object,
    *,
    max_retries: int = 4,
    backoff_base_seconds: float = 1.0,
    sleep: object = None,
    random_uniform: object = None,
) -> FootballDataSource:
    client = httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    return FootballDataSource(
        base_url="https://example.test/mmz4281",
        raw_dir=raw_dir,
        max_retries=max_retries,
        backoff_base_seconds=backoff_base_seconds,
        client=client,
        sleep=sleep if sleep is not None else (lambda _: None),  # type: ignore[arg-type]
        random_uniform=(
            random_uniform if random_uniform is not None else (lambda low, high: high)  # type: ignore[arg-type]
        ),
    )


def test_url_and_cache_path_follow_football_data_layout(tmp_path: Path) -> None:
    source = _source(tmp_path / "raw", lambda request: httpx.Response(200, content=b"x"))

    assert source.url_for(LEAGUE, SEASON) == "https://example.test/mmz4281/2324/E0.csv"
    assert source.raw_path_for(LEAGUE, SEASON) == tmp_path / "raw" / "E0" / "2324.csv"


def test_download_is_written_atomically_then_served_from_cache(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=b"Date,HomeTeam\n")

    raw_dir = tmp_path / "raw"
    source = _source(raw_dir, handler)

    first = source.fetch(LEAGUE, SEASON)
    assert first.from_cache is False
    assert first.content == b"Date,HomeTeam\n"
    assert Path(first.raw_path) == raw_dir / "E0" / "2324.csv"
    assert Path(first.raw_path).read_bytes() == b"Date,HomeTeam\n"
    assert not list(raw_dir.rglob("*.part"))

    second = source.fetch(LEAGUE, SEASON)
    assert second.from_cache is True
    assert second.content == first.content
    assert calls == ["https://example.test/mmz4281/2324/E0.csv"]


def test_transient_errors_are_retried_then_succeed(tmp_path: Path) -> None:
    responses = iter(
        [
            httpx.Response(503),
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, content=b"ok"),
        ]
    )
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return next(responses)

    waits: list[float] = []
    source = _source(
        tmp_path / "raw",
        handler,
        max_retries=4,
        backoff_base_seconds=1.0,
        sleep=waits.append,
        random_uniform=lambda low, high: high,
    )

    result = source.fetch(LEAGUE, SEASON)

    assert result.content == b"ok"
    assert len(calls) == 3
    # Attempt 1: full-jitter cap 1.0 -> 1.0. Attempt 2: Retry-After: 0 -> 0.0.
    assert waits == [1.0, 0.0]


def test_backoff_caps_grow_exponentially_with_full_jitter(tmp_path: Path) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] < 4:
            return httpx.Response(500)
        return httpx.Response(200, content=b"ok")

    uniform_calls: list[tuple[float, float]] = []

    def fake_uniform(low: float, high: float) -> float:
        uniform_calls.append((low, high))
        return low  # worst case: zero wait, still valid jitter

    source = _source(
        tmp_path / "raw",
        handler,
        max_retries=4,
        backoff_base_seconds=1.0,
        random_uniform=fake_uniform,
    )

    assert source.fetch(LEAGUE, SEASON).content == b"ok"
    assert uniform_calls == [(0.0, 1.0), (0.0, 2.0), (0.0, 4.0)]


def test_connection_errors_are_retried(tmp_path: Path) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] <= 2:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, content=b"ok")

    source = _source(tmp_path / "raw", handler, max_retries=3)

    assert source.fetch(LEAGUE, SEASON).content == b"ok"
    assert calls["count"] == 3


def test_persistent_server_error_raises_after_budget_and_leaves_no_file(
    tmp_path: Path,
) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(500)

    raw_dir = tmp_path / "raw"
    source = _source(raw_dir, handler, max_retries=3)

    with pytest.raises(SourceError, match="after 3 attempts"):
        source.fetch(LEAGUE, SEASON)

    assert calls["count"] == 3
    assert not (raw_dir / "E0" / "2324.csv").exists()
    assert not list(raw_dir.rglob("*.part"))


def test_client_error_is_not_retried_and_writes_nothing(tmp_path: Path) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(404)

    raw_dir = tmp_path / "raw"
    source = _source(raw_dir, handler, max_retries=4)

    with pytest.raises(SourceError, match="not retryable"):
        source.fetch(LEAGUE, SEASON)

    assert calls["count"] == 1
    assert not (raw_dir / "E0" / "2324.csv").exists()


def test_html_error_page_returned_with_200_is_rejected(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<!DOCTYPE html><html>error</html>")

    raw_dir = tmp_path / "raw"
    source = _source(raw_dir, handler)

    with pytest.raises(SourceError, match="HTML"):
        source.fetch(LEAGUE, SEASON)
    assert not (raw_dir / "E0" / "2324.csv").exists()


def test_empty_response_is_rejected(tmp_path: Path) -> None:
    source = _source(tmp_path / "raw", lambda request: httpx.Response(200, content=b""))

    with pytest.raises(SourceError, match="empty"):
        source.fetch(LEAGUE, SEASON)


def test_force_bypasses_cache_and_overwrites_file(tmp_path: Path) -> None:
    contents = iter([b"v1", b"v2"])
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(200, content=next(contents))

    raw_dir = tmp_path / "raw"
    source = _source(raw_dir, handler)

    assert source.fetch(LEAGUE, SEASON).content == b"v1"
    forced = source.fetch(LEAGUE, SEASON, force=True)

    assert forced.from_cache is False
    assert forced.content == b"v2"
    assert (raw_dir / "E0" / "2324.csv").read_bytes() == b"v2"
    assert calls["count"] == 2


def test_zero_byte_cache_file_is_discarded_and_refetched(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"fresh")

    raw_dir = tmp_path / "raw"
    cached = raw_dir / "E0" / "2324.csv"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"")

    result = _source(raw_dir, handler).fetch(LEAGUE, SEASON)

    assert result.from_cache is False
    assert cached.read_bytes() == b"fresh"
