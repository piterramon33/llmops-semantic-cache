"""When embeddings or Redis fail, the cache steps aside and the model still answers."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

from .conftest import make_cache

Q = [{"role": "user", "content": "Tell me the capital of France"}]


class OutOfCredits(Exception):
    """Stands in for openai.RateLimitError (429, no credits)."""


async def _raise(*_args, **_kwargs):
    raise OutOfCredits("You have no credits remaining")


async def _redis_down(*_args, **_kwargs):
    raise ConnectionError("Redis is unreachable")


async def test_embedding_failure_falls_back_to_the_model(cache, llm, monkeypatch):
    monkeypatch.setattr(cache.embedder, "embed", _raise)
    result = await cache.complete(Q)
    assert result.response.startswith("answer #1") and not result.cached
    assert result.cache_error == "embedding failed: OutOfCredits"
    # stored for exact repeats only: in Redis, not in FAISS
    assert result.entry_id is not None and cache.index.size == 0
    assert len(llm.calls) == 1

    s = await cache.summary()
    assert (s["requests"], s["misses"], s["degraded"]) == (1, 1, 1)
    assert s["hit_rate"] == 0.0  # the exact-repeat lookup ran and missed
    events = await cache.store.events()
    assert events[0]["cache_error"] == "embedding failed: OutOfCredits"


async def test_misses_during_an_embedding_outage_count_in_the_hit_rate(cache, monkeypatch):
    await cache.complete(Q)  # miss, stored
    await cache.complete(Q)  # hit
    original = cache.embedder.embed
    monkeypatch.setattr(cache.embedder, "embed", _raise)
    # degraded: only the exact-repeat lookup ran, and a reworded prompt misses it
    await cache.complete([{"role": "user", "content": "tell me the capital of France please"}])
    monkeypatch.setattr(cache.embedder, "embed", original)
    s = await cache.summary()
    assert (s["requests"], s["hits"], s["degraded"]) == (3, 1, 1)
    assert s["hit_rate"] == pytest.approx(1 / 3)


async def test_hit_rate_matches_hits_and_misses_throughout_an_outage(cache, monkeypatch):
    monkeypatch.setattr(cache.embedder, "embed", _raise)
    other = [{"role": "user", "content": "How do I rotate my API key?"}]
    for messages in (Q, Q, other, other):
        await cache.complete(messages)
    s = await cache.summary()
    assert (s["hits"], s["misses"]) == (2, 2) and s["hit_rate"] == pytest.approx(0.5)


async def test_requests_redis_never_looked_up_stay_out_of_the_hit_rate(cache, monkeypatch):
    await cache.complete(Q)  # miss
    await cache.complete(Q)  # hit
    monkeypatch.setattr(cache.store, "get_exact", _redis_down)
    monkeypatch.setattr(cache, "lookup", _redis_down)
    assert (await cache.complete(Q)).cache_error == "cache lookup failed: ConnectionError"
    s = await cache.summary()
    assert (s["requests"], s["misses"]) == (3, 2) and s["hit_rate"] == pytest.approx(0.5)


async def test_redis_failure_during_lookup_falls_back(cache, llm, monkeypatch):
    await cache.complete(Q)
    monkeypatch.setattr(cache.store, "get_entry", _redis_down)
    result = await cache.complete(Q)
    assert not result.cached and len(llm.calls) == 2
    assert result.cache_error == "cache lookup failed: ConnectionError"


async def test_redis_failure_while_storing_still_returns_the_answer(cache, monkeypatch):
    monkeypatch.setattr(cache.store, "save_entry", _redis_down)
    result = await cache.complete(Q)
    assert result.response.startswith("answer #1")
    assert result.entry_id is None and cache.index.size == 0  # FAISS stays in step with Redis
    assert result.cache_error == "cache store failed: ConnectionError"


async def test_metrics_failure_never_fails_the_request(cache, monkeypatch):
    monkeypatch.setattr(cache.store, "record_event", _redis_down)
    monkeypatch.setattr(cache.store, "record_entry_hit", _redis_down)
    assert not (await cache.complete(Q)).cached
    assert (await cache.complete(Q)).cached  # hits still served


async def test_model_errors_still_reach_the_caller(cache, llm, monkeypatch):
    monkeypatch.setattr(cache.embedder, "embed", _raise)
    monkeypatch.setattr(llm, "complete", _raise)
    with pytest.raises(OutOfCredits):
        await cache.complete(Q)


def test_api_returns_200_with_cache_error(redis, llm, monkeypatch):
    cache = make_cache(redis, llm)
    monkeypatch.setattr(cache.embedder, "embed", _raise)
    with TestClient(create_app(cache)) as client:
        body = client.post("/v1/chat", json={"prompt": "Tell me the capital of France"}).json()
        assert body["cached"] is False and body["cache_error"] == "embedding failed: OutOfCredits"
        assert client.get("/api/metrics").json()["summary"]["degraded"] == 1
