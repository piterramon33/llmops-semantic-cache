"""Expired entries leave FAISS even when no search ever comes close to them."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app, prune_periodically
from app.vector_index import VectorIndex

from .conftest import make_cache

A = [{"role": "user", "content": "Tell me the capital of France"}]
B = [{"role": "user", "content": "How do I rotate my API key?"}]


async def test_an_expired_entry_nobody_asks_about_leaves_the_index(cache, redis):
    first = await cache.complete(A)
    await cache.complete(B)
    await redis.delete(f"test:entry:{first.entry_id}")  # TTL expiry; A is never asked again
    assert (await cache.summary())["cache_entries"] == 2

    assert await cache.prune_expired() == 1
    assert (await cache.summary())["cache_entries"] == 1
    assert (await cache.complete(B)).cached  # the live entry is untouched


async def test_an_emptied_namespace_is_dropped(cache, redis):
    first = await cache.complete(A, system="Answer in French.")
    await cache.complete(A)
    assert cache.index.namespaces == 2
    await redis.delete(f"test:entry:{first.entry_id}")
    assert await cache.prune_expired() == 1
    assert cache.index.namespaces == 1


async def test_nothing_is_removed_when_redis_fails(cache, redis, monkeypatch):
    await cache.complete(A)
    await cache.complete(B)

    async def redis_down(*_args, **_kwargs):
        raise ConnectionError("Redis is unreachable")

    monkeypatch.setattr(cache.store, "existing", redis_down)
    with pytest.raises(ConnectionError):
        await cache.prune_expired()
    assert cache.index.size == 2


async def test_existing_checks_in_batches(cache, redis):
    ids = [(await cache.complete([{"role": "user", "content": f"question number {n}"}])).entry_id
           for n in range(5)]
    await redis.delete(f"test:entry:{ids[1]}", f"test:entry:{ids[3]}")
    assert await cache.store.existing(ids + [999], batch=2) == {ids[0], ids[2], ids[4]}
    assert await cache.store.existing([]) == set()


def test_remove_many_and_ids():
    index = VectorIndex(dim=3)
    for entry_id, vec in [(1, [1, 0, 0]), (2, [0, 1, 0]), (3, [0, 0, 1])]:
        index.add("ns", entry_id, np.array(vec, dtype=np.float32))
    index.add("other", 4, np.array([1, 0, 0], dtype=np.float32))
    assert index.ids() == {"ns": [1, 2, 3], "other": [4]}
    assert index.remove_many("ns", [1, 3, 99]) == 2
    assert index.ids() == {"ns": [2], "other": [4]}
    assert index.remove_many("missing", [1]) == 0
    index.remove("other", 4)
    assert index.ids() == {"ns": [2]} and index.namespaces == 1


async def test_the_background_loop_survives_a_failed_sweep(cache, redis, monkeypatch):
    first = await cache.complete(A)
    await redis.delete(f"test:entry:{first.entry_id}")
    real, calls = cache.prune_expired, []

    async def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("Redis blip")
        return await real()

    monkeypatch.setattr(cache, "prune_expired", flaky)
    task = asyncio.create_task(prune_periodically(cache, 0.01))
    for _ in range(200):
        if cache.index.size == 0:
            break
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(calls) >= 2 and cache.index.size == 0


def test_the_app_starts_and_stops_with_the_pruner_running(redis, llm):
    cache = make_cache(redis, llm)
    with TestClient(create_app(cache, prune_interval=0.05)) as client:
        assert client.post("/v1/chat", json={"prompt": "Tell me the capital of France"}).status_code == 200
    with TestClient(create_app(make_cache(redis, llm), prune_interval=0)) as client:  # disabled
        assert client.get("/healthz").json()["status"] == "ok"
