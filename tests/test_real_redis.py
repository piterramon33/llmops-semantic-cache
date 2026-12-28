"""The same cache against a real Redis server, for what fakeredis can't vouch for: Redis's own
TTL expiry and its eviction when memory runs out.

Skipped unless TEST_REDIS_URL points at a Redis database these tests may wipe, for example
redis://localhost:6379/15. The eviction test also changes the server's memory settings for a
moment, so it runs only with TEST_REDIS_ALLOW_CONFIG=1 as well: never point it at a Redis you use.
CI runs both against a throwaway Redis service.
"""

from __future__ import annotations

import asyncio
import os

import pytest

from .conftest import FakeLLM, make_cache
from .test_entry_count import counts, exact_only_entry
from .test_exact_match import counted

URL = os.environ.get("TEST_REDIS_URL")
ALLOW_CONFIG = os.environ.get("TEST_REDIS_ALLOW_CONFIG") == "1"

pytestmark = pytest.mark.skipif(not URL, reason="set TEST_REDIS_URL to run against a real Redis")

A = [{"role": "user", "content": "Tell me the capital of France"}]


@pytest.fixture
async def real_redis():
    from redis.asyncio import Redis

    client = Redis.from_url(URL)
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()


async def test_answers_are_served_from_a_real_redis(real_redis):
    llm = FakeLLM()
    cache = make_cache(real_redis, llm)
    first = await cache.complete(A)
    again = await cache.complete(A)
    assert not first.cached and again.cached
    assert again.response == first.response and len(llm.calls) == 1
    assert await counts(cache) == (1, 0)


async def test_redis_expires_answers_and_the_sweep_drops_them(real_redis):
    cache = make_cache(real_redis, FakeLLM(), ttl=2)
    first = await cache.complete(A)
    await exact_only_entry(cache)
    assert await counts(cache) == (2, 1)
    assert await real_redis.ttl(f"test:entry:{first.entry_id}") > 0

    await asyncio.sleep(3)  # past the TTL: Redis itself deletes the keys
    assert await real_redis.exists(f"test:entry:{first.entry_id}") == 0
    assert await counts(cache) == (0, 0)
    assert await cache.prune_expired() == 1  # A's vector leaves the in-memory index
    assert cache.index.namespaces == 0
    assert not (await cache.complete(A)).cached


@pytest.mark.skipif(not ALLOW_CONFIG, reason="set TEST_REDIS_ALLOW_CONFIG=1 to let it change maxmemory")
async def test_answers_redis_evicts_stop_being_counted(real_redis):
    llm = FakeLLM()
    llm.text = "x" * 20_000
    cache = make_cache(real_redis, llm, ttl=3600)  # a TTL makes the answers evictable
    embedder = counted(cache)
    embedder.fail = True  # store exact-repeat-only answers, which FAISS never holds

    old = {(k.decode() if isinstance(k, bytes) else k): v
           for k, v in (await real_redis.config_get("maxmemory*")).items()}
    used = (await real_redis.info("memory"))["used_memory"]
    await real_redis.config_set("maxmemory-policy", "volatile-lru")
    await real_redis.config_set("maxmemory", used + 2_000_000)
    try:
        stored = 300  # about 6 MB of answers, three times the room left
        for i in range(stored):
            await cache.complete([{"role": "user", "content": f"Question number {i}"}])
        assert (await real_redis.info("stats"))["evicted_keys"] > 0
    finally:
        await real_redis.config_set("maxmemory", old["maxmemory"])
        await real_redis.config_set("maxmemory-policy", old["maxmemory-policy"])

    left = len([k async for k in real_redis.scan_iter("test:entry:*")])
    assert 0 < left < stored
    assert await counts(cache) == (stored, stored)  # nothing has noticed the evictions yet
    assert await cache.prune_expired() == 0  # no vectors to remove
    assert await counts(cache) == (left, left)
