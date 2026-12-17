"""While embeddings are down, answers are still stored, for exact repeats only."""

from __future__ import annotations

from .conftest import EXPECTED_MISS_COST, make_cache
from .test_exact_match import counted

Q = [{"role": "user", "content": "Tell me the capital of France"}]
REWORDED = [{"role": "user", "content": "tell me the capital of France please"}]


async def test_a_repeat_during_the_outage_is_served_from_the_cache(cache, llm):
    embedder = counted(cache)
    embedder.fail = True
    first = await cache.complete(Q)
    assert not first.cached and first.cache_error == "embedding failed: ConnectionError"
    assert first.entry_id is not None and cache.index.size == 0

    hit = await cache.complete(Q)
    assert hit.cached and hit.verification == "skipped_exact" and hit.cache_error is None
    assert hit.entry_id == first.entry_id and hit.response == first.response
    assert hit.saved_usd == EXPECTED_MISS_COST and len(llm.calls) == 1

    s = await cache.summary()
    assert (s["requests"], s["hits"], s["misses"], s["degraded"], s["not_stored"]) == (2, 1, 1, 1, 0)


async def test_an_entry_without_embedding_is_never_a_semantic_match(cache, llm):
    embedder = counted(cache)
    embedder.fail = True
    await cache.complete(Q)
    embedder.fail = False
    result = await cache.complete(REWORDED)  # would match Q if Q had an embedding
    assert not result.cached and len(llm.calls) == 2
    assert cache.index.size == 1  # only the reworded prompt, stored normally


async def test_rebuilding_the_index_skips_entries_without_embedding(redis, llm):
    cache = make_cache(redis, llm)
    counted(cache).fail = True
    await cache.complete(Q)

    restarted = make_cache(redis, llm)  # a new process: FAISS is rebuilt from Redis
    assert await restarted.rebuild_index() == 0 and restarted.index.size == 0
    assert (await restarted.complete(Q)).cached and len(llm.calls) == 1


async def test_unshareable_answers_are_still_not_stored(cache, llm, redis):
    counted(cache).fail = True
    llm.stop_reason = "max_tokens"
    result = await cache.complete(Q)
    assert result.entry_id is None
    llm.stop_reason, llm.text = "end_turn", "   "
    assert (await cache.complete(Q)).entry_id is None  # blank answers aren't stored either
    assert [k async for k in redis.scan_iter(match="test:entry:*")] == []
    assert [k async for k in redis.scan_iter(match="test:exact:*")] == []


async def test_entry_without_embedding_gets_the_ttl(redis, llm):
    cache = make_cache(redis, llm, ttl=60)
    counted(cache).fail = True
    first = await cache.complete(Q)
    assert 0 < await redis.ttl(f"test:entry:{first.entry_id}") <= 60
    [key] = [k async for k in redis.scan_iter(match="test:exact:*")]
    assert 0 < await redis.ttl(key) <= 60


async def test_clear_removes_entries_without_embedding(cache, llm, redis):
    counted(cache).fail = True
    await cache.complete(Q)
    assert await cache.clear() == 1
    assert not (await cache.complete(Q)).cached and len(llm.calls) == 2
