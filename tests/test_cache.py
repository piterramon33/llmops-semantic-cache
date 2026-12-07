from __future__ import annotations

import numpy as np
import pytest

from app.cache import cache_namespace
from app.vector_index import VectorIndex

from .conftest import EXPECTED_MISS_COST, make_cache

Q = [{"role": "user", "content": "Tell me the capital of France"}]
PARAPHRASE = [{"role": "user", "content": "tell me the capital of France please"}]
UNRELATED = [{"role": "user", "content": "How do I bake sourdough bread at home"}]


async def test_miss_then_semantic_hit(cache, llm):
    first = await cache.complete(Q)
    assert not first.cached and len(llm.calls) == 1
    assert first.cost_usd == pytest.approx(EXPECTED_MISS_COST)

    second = await cache.complete(PARAPHRASE)
    assert second.cached, "a near-duplicate prompt should be served from cache"
    assert len(llm.calls) == 1, "the model must not be called on a hit"
    assert second.response == first.response
    assert second.similarity >= cache.threshold
    assert second.saved_usd == pytest.approx(EXPECTED_MISS_COST)
    assert second.matched_prompt == Q[0]["content"]


async def test_unrelated_prompt_misses(cache, llm):
    await cache.complete(Q)
    result = await cache.complete(UNRELATED)
    assert not result.cached and len(llm.calls) == 2


async def test_threshold_override_can_force_a_miss(cache, llm):
    await cache.complete(Q)
    result = await cache.complete(PARAPHRASE, threshold=0.999)
    assert not result.cached and len(llm.calls) == 2


async def test_system_prompt_and_history_scope_the_cache(cache, llm):
    await cache.complete(Q, system="Answer in English.")
    assert not (await cache.complete(Q, system="Answer in Spanish.")).cached
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert not (await cache.complete(history + Q, system="Answer in English.")).cached
    assert (await cache.complete(Q, system="Answer in English.")).cached
    assert len(llm.calls) == 3


async def test_refusals_and_truncated_answers_are_not_cached(cache, llm):
    for reason in ("refusal", "max_tokens"):
        llm.stop_reason = reason
        result = await cache.complete(Q)
        assert not result.cached and result.entry_id is None
    llm.stop_reason = "end_turn"
    assert not (await cache.complete(Q)).cached
    assert (await cache.complete(Q)).cached
    summary = await cache.summary()
    assert summary["not_stored"] == 2


async def test_bypass_skips_lookup_and_hit_rate(cache, llm):
    await cache.complete(Q)
    result = await cache.complete(Q, bypass_cache=True)
    assert not result.cached and len(llm.calls) == 2
    await cache.complete(Q)  # hit
    summary = await cache.summary()
    # 3 requests, 1 bypassed -> 2 lookups, 1 hit
    assert summary["requests"] == 3 and summary["hits"] == 1
    assert summary["hit_rate"] == pytest.approx(0.5)


async def test_expired_entry_is_a_miss_and_leaves_the_index(cache, llm, redis):
    first = await cache.complete(Q)
    await redis.delete(f"test:entry:{first.entry_id}")  # simulate TTL expiry
    result = await cache.complete(Q)
    assert not result.cached and len(llm.calls) == 2
    assert cache.index.size == 1  # stale id removed, new one added


async def test_ttl_is_set_on_entries(redis, llm):
    cache = make_cache(redis, llm, ttl=60)
    result = await cache.complete(Q)
    ttl = await redis.ttl(f"test:entry:{result.entry_id}")
    assert 0 < ttl <= 60


async def test_index_rebuilds_from_redis_after_restart(redis, llm):
    await make_cache(redis, llm).complete(Q)
    restarted = make_cache(redis, llm)  # fresh process: empty FAISS
    assert restarted.index.size == 0
    assert await restarted.rebuild_index() == 1
    assert (await restarted.complete(PARAPHRASE)).cached
    assert len(llm.calls) == 1


async def test_metrics_track_hit_rate_and_dollars_saved(cache):
    await cache.complete(Q)
    await cache.complete(Q)
    await cache.complete(PARAPHRASE)
    await cache.complete(UNRELATED)
    s = await cache.summary()
    assert (s["requests"], s["hits"], s["misses"]) == (4, 2, 2)
    assert s["hit_rate"] == pytest.approx(0.5)
    assert s["saved_usd"] == pytest.approx(2 * EXPECTED_MISS_COST)
    assert s["llm_spend_usd"] == pytest.approx(2 * EXPECTED_MISS_COST)
    assert s["tokens_saved"] == 3_000
    events = await cache.store.events()
    assert len(events) == 4 and events[0]["prompt"] == UNRELATED[0]["content"]  # newest first


async def test_messages_must_end_with_user_turn(cache):
    with pytest.raises(ValueError):
        await cache.complete([{"role": "assistant", "content": "hi"}])


def test_namespace_is_stable_and_sensitive():
    a = cache_namespace("m", "sys", [])
    assert a == cache_namespace("m", "sys", [])
    assert a != cache_namespace("m2", "sys", [])
    assert a != cache_namespace("m", "other", [])
    assert a != cache_namespace("m", "sys", [{"role": "user", "content": "x"}])


def test_vector_index_search_and_remove():
    index = VectorIndex(dim=3)
    index.add("ns", 1, np.array([1, 0, 0], dtype=np.float32))
    index.add("ns", 2, np.array([0, 1, 0], dtype=np.float32))
    index.add("other", 3, np.array([1, 0, 0], dtype=np.float32))
    hits = index.search("ns", np.array([0.9, 0.1, 0], dtype=np.float32))
    assert hits[0][0] == 1 and hits[0][1] > hits[1][1]
    index.remove("ns", 1)
    assert [i for i, _ in index.search("ns", np.array([1, 0, 0], dtype=np.float32))] == [2]
    assert index.search("missing", np.array([1, 0, 0], dtype=np.float32)) == []
    with pytest.raises(ValueError):
        index.add("ns", 9, np.ones(4, dtype=np.float32))
