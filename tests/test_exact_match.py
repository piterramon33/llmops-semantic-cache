"""Step 00: an exact repeat is served from Redis before any embedding call."""

from __future__ import annotations

from .conftest import EXPECTED_MISS_COST, FakeVerifier, make_cache

Q = [{"role": "user", "content": "Tell me the capital of France"}]


class CountingEmbedder:
    """Wraps the cache's embedder and counts calls; can be switched to fail."""

    def __init__(self, inner):
        self.inner, self.calls, self.fail = inner, 0, False
        self.dim, self.price_per_mtok = inner.dim, inner.price_per_mtok

    async def embed(self, text):
        self.calls += 1
        if self.fail:
            raise ConnectionError("embeddings are down")
        return await self.inner.embed(text)


def counted(cache):
    cache.embedder = CountingEmbedder(cache.embedder)
    return cache.embedder


async def test_exact_repeat_skips_embedding_and_verification(redis, llm):
    verifier = FakeVerifier(same_answer=False)  # would reject, but must not be asked
    cache = make_cache(redis, llm, verifier=verifier)
    embedder = counted(cache)
    first = await cache.complete(Q)
    hit = await cache.complete(Q)
    assert hit.cached and hit.verification == "skipped_exact" and hit.similarity == 1.0
    assert hit.entry_id == first.entry_id and hit.response == first.response
    assert embedder.calls == 1 and verifier.calls == [] and len(llm.calls) == 1
    assert hit.cost_usd == 0.0 and hit.saved_usd == EXPECTED_MISS_COST

    s = await cache.summary()
    assert (s["requests"], s["hits"], s["misses"]) == (2, 1, 1) and s["hit_rate"] == 0.5


async def test_surrounding_whitespace_still_counts_as_exact(cache):
    embedder = counted(cache)
    await cache.complete(Q)
    hit = await cache.complete([{"role": "user", "content": "  Tell me the capital of France\n"}])
    assert hit.cached and hit.verification == "skipped_exact" and embedder.calls == 1


async def test_exact_repeats_are_served_while_embeddings_are_down(cache, llm):
    embedder = counted(cache)
    await cache.complete(Q)
    embedder.fail = True
    hit = await cache.complete(Q)
    assert hit.cached and hit.cache_error is None and len(llm.calls) == 1
    assert (await cache.summary())["degraded"] == 0


async def test_bypass_cache_skips_the_exact_path(cache, llm):
    await cache.complete(Q)
    result = await cache.complete(Q, bypass_cache=True)
    assert not result.cached and len(llm.calls) == 2


async def test_exact_match_is_scoped_to_the_namespace(cache, llm):
    await cache.complete(Q, system="Answer in French.")
    result = await cache.complete(Q, system="Answer in German.")
    assert not result.cached and len(llm.calls) == 2


async def test_clear_removes_exact_keys(cache, llm, redis):
    await cache.complete(Q)
    await cache.clear()
    assert [k async for k in redis.scan_iter(match="test:exact:*")] == []
    assert not (await cache.complete(Q)).cached and len(llm.calls) == 2


async def test_expired_exact_key_target_falls_through(cache, llm, redis):
    first = await cache.complete(Q)
    await redis.delete(f"test:entry:{first.entry_id}")  # entry gone, exact key left behind
    result = await cache.complete(Q)
    assert not result.cached and len(llm.calls) == 2


async def test_exact_key_gets_the_entry_ttl(redis, llm):
    cache = make_cache(redis, llm, ttl=60)
    await cache.complete(Q)
    [key] = [k async for k in redis.scan_iter(match="test:exact:*")]
    assert 0 < await redis.ttl(key) <= 60


async def test_exact_lookup_failure_falls_back_to_the_semantic_path(cache, llm, monkeypatch):
    await cache.complete(Q)

    async def broken(*_args, **_kwargs):
        raise ConnectionError("Redis blip")

    monkeypatch.setattr(cache.store, "get_exact", broken)
    hit = await cache.complete(Q)  # still found through embedding + FAISS
    assert hit.cached and hit.verification is None and len(llm.calls) == 1
