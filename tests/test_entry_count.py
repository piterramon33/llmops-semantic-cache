"""The entry count covers every stored answer, including ones FAISS doesn't hold."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.main import create_app

from .conftest import make_cache
from .test_exact_match import counted

A = [{"role": "user", "content": "Tell me the capital of France"}]
B = [{"role": "user", "content": "How do I rotate my API key?"}]


async def counts(cache) -> tuple[int, int]:
    s = await cache.summary()
    return s["cache_entries"], s["exact_only_entries"]


async def one_of_each(cache) -> None:
    """One normal entry, and one stored while embeddings were down."""
    embedder = counted(cache)
    await cache.complete(A)
    embedder.fail = True
    await cache.complete(B)
    embedder.fail = False


async def test_answers_stored_without_an_embedding_are_counted(cache):
    assert await counts(cache) == (0, 0)
    await one_of_each(cache)
    assert await counts(cache) == (2, 1) and cache.index.size == 1
    await cache.complete(A)  # hits don't add entries
    await cache.complete(B)
    assert await counts(cache) == (2, 1)


async def test_expired_entries_are_not_counted(redis, llm, monkeypatch):
    cache = make_cache(redis, llm, ttl=60)
    await one_of_each(cache)
    assert await counts(cache) == (2, 1)
    later = time.time() + 61
    monkeypatch.setattr("app.store.time.time", lambda: later)
    assert await cache.store.count_entries() == (0, 0)
    assert await redis.zcard("test:entries") == 0  # trimmed, so the set doesn't grow forever


async def test_clearing_the_cache_resets_the_count(cache):
    await one_of_each(cache)
    await cache.clear()
    assert await counts(cache) == (0, 0)


async def test_entries_from_before_counting_are_tracked_at_startup(redis, llm):
    await one_of_each(make_cache(redis, llm, ttl=60))
    await redis.delete("test:entries", "test:exact_only")  # as an older version would have left it

    restarted = make_cache(redis, llm, ttl=5)  # the setting changed; the entries keep their own TTL
    assert await restarted.rebuild_index() == 1
    assert await counts(restarted) == (2, 1)
    _, expires = (await redis.zrange("test:entries", 0, 0, withscores=True))[0]
    assert 50 < expires - time.time() <= 61


async def test_entries_without_a_ttl_are_counted_after_a_restart(redis, llm):
    await one_of_each(make_cache(redis, llm))
    await redis.delete("test:entries", "test:exact_only")
    restarted = make_cache(redis, llm)
    await restarted.rebuild_index()
    assert await counts(restarted) == (2, 1)


def test_healthz_reports_stored_and_indexed_entries(redis, llm):
    cache = make_cache(redis, llm)
    embedder = counted(cache)
    with TestClient(create_app(cache)) as client:
        client.post("/v1/chat", json={"prompt": "Tell me the capital of France"})
        embedder.fail = True
        client.post("/v1/chat", json={"prompt": "How do I rotate my API key?"})
        body = client.get("/healthz").json()
    assert (body["cache_entries"], body["indexed_entries"]) == (2, 1)


async def exact_only_entry(cache) -> int:
    """Store B while embeddings are down; return its entry id."""
    embedder = counted(cache)
    embedder.fail = True
    result = await cache.complete(B)
    embedder.fail = False
    return result.entry_id


async def exact_key_for(redis, entry_id: int) -> str:
    for key in [k async for k in redis.scan_iter("test:exact:*")]:
        if int(await redis.get(key)) == entry_id:
            return key
    raise AssertionError(f"no exact key for entry {entry_id}")


async def test_the_sweep_stops_counting_an_evicted_exact_only_answer(cache, redis):
    await cache.complete(A)
    gone = await exact_only_entry(cache)
    # Redis evicts the answer and its exact key, so no lookup will ever notice.
    await redis.delete(f"test:entry:{gone}", await exact_key_for(redis, gone))
    assert await counts(cache) == (2, 1)

    assert await cache.prune_expired() == 0  # no vector to remove: it was never indexed
    assert await counts(cache) == (1, 0)
    assert (await cache.complete(A)).cached  # the indexed answer is untouched


async def test_an_exact_lookup_that_finds_the_answer_gone_stops_counting_it(cache, redis):
    gone = await exact_only_entry(cache)
    entry = await cache.store.get_entry(gone)
    await redis.delete(f"test:entry:{gone}")  # evicted; its exact key is still there
    assert await counts(cache) == (1, 1)

    assert await cache.store.get_exact(entry.namespace, entry.prompt) is None
    assert await counts(cache) == (0, 0)  # at once, not at the next sweep


async def test_the_sweep_keeps_live_exact_only_answers(cache, redis):
    await cache.complete(A)
    await exact_only_entry(cache)
    assert await cache.prune_expired() == 0
    assert await counts(cache) == (2, 1)
    assert (await cache.complete(B)).cached  # still served as an exact repeat
