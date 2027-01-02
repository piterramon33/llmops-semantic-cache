"""RATE_LIMIT_PER_MINUTE: past the limit, chat answers 429 and the request never reaches Claude."""

from __future__ import annotations

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.store import RedisStore

from .conftest import make_cache


def app_client(redis, llm, rate_limit, **kwargs) -> TestClient:
    return TestClient(create_app(make_cache(redis, llm), api_key=kwargs.pop("api_key", ""),
                                 rate_limit=rate_limit, **kwargs))


def ask(client, n, stream=False):
    return client.post("/v1/chat", json={"prompt": f"question number {n} about rivers", "stream": stream})


def test_no_limit_when_it_is_off(redis, llm):
    with app_client(redis, llm, rate_limit=0) as c:
        assert [ask(c, n).status_code for n in range(6)] == [200] * 6


def test_over_the_limit_gets_429_and_never_reaches_claude(redis, llm):
    with app_client(redis, llm, rate_limit=2) as c:
        codes = [ask(c, n).status_code for n in range(3)]
        refused = ask(c, 3)
        assert codes == [200, 200, 429] and refused.status_code == 429
        assert 1 <= int(refused.headers["Retry-After"]) <= 60
        assert "2 chat requests per minute" in refused.json()["detail"]
        assert len(llm.calls) == 2

        # Metrics, the Prometheus export and health are not limited, and they count the refusals.
        assert c.get("/api/metrics").status_code == 200
        assert "semcache_rate_limited_total 2" in c.get("/metrics").text
        assert c.get("/healthz").status_code == 200


def test_streamed_requests_are_counted_and_refused_before_any_event(redis, llm):
    with app_client(redis, llm, rate_limit=1) as c:
        assert ask(c, 1, stream=True).status_code == 200
        refused = ask(c, 2, stream=True)
        assert refused.status_code == 429 and refused.headers["content-type"].startswith("application/json")
        assert len(llm.calls) == 1


def test_requests_without_the_key_are_refused_before_they_are_counted(redis, llm):
    with app_client(redis, llm, rate_limit=1, api_key="k") as c:
        assert [c.post("/v1/chat", json={"prompt": "hi"}).status_code for _ in range(3)] == [401] * 3
        ok = c.post("/v1/chat", json={"prompt": "hi"}, headers={"Authorization": "Bearer k"})
        assert ok.status_code == 200


def test_a_redis_failure_lets_the_request_through(redis, llm, monkeypatch):
    async def broken(self, client, window_seconds=60):
        raise ConnectionError("redis is down")

    monkeypatch.setattr(RedisStore, "count_request", broken)
    with app_client(redis, llm, rate_limit=1) as c:
        assert [ask(c, n).status_code for n in range(3)] == [200] * 3


def test_the_address_is_hashed_before_it_goes_into_redis(redis, llm):
    with app_client(redis, llm, rate_limit=5) as c:
        ask(c, 1)

    async def keys():
        return [k.decode() for k in await redis.keys("test:ratelimit:*")]

    found = asyncio.run(keys())
    assert len(found) == 1 and "testclient" not in found[0]


def test_the_limit_can_come_from_the_environment(redis, llm, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    get_settings.cache_clear()
    with TestClient(create_app(make_cache(redis, llm), api_key="")) as c:
        assert [ask(c, n).status_code for n in range(2)] == [200, 429]


# --- the counter itself -------------------------------------------------------

@pytest.fixture
def store(redis):
    return RedisStore(redis, prefix="test")


@pytest.fixture
def clock(monkeypatch):
    now = [125.5]
    monkeypatch.setattr(time, "time", lambda: now[0])
    return now


async def test_clients_are_counted_apart(store, clock):
    assert [(await store.count_request("a"))[0] for _ in range(2)] == [1, 2]
    assert (await store.count_request("b"))[0] == 1


async def test_retry_after_is_the_rest_of_the_minute(store, clock):
    assert await store.count_request("a") == (1, 55)  # 125.5 s: the window ends at 180 s
    clock[0] = 179.9
    assert await store.count_request("a") == (2, 1)  # never 0, so a client always waits a little


async def test_a_new_minute_starts_a_new_count(store, clock):
    for _ in range(3):
        await store.count_request("a")
    clock[0] = 180.0
    assert (await store.count_request("a"))[0] == 1
