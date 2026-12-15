"""Identical requests that arrive while one is in flight share its answer instead of each calling the model."""

from __future__ import annotations

import asyncio

import pytest

from .conftest import EXPECTED_MISS_COST, FakeLLM, FakeVerifier, make_cache

Q = [{"role": "user", "content": "Tell me the capital of France"}]
PARAPHRASE = [{"role": "user", "content": "tell me the capital of France please"}]
OTHER = [{"role": "user", "content": "How do I keep a sourdough starter alive?"}]


class GatedLLM(FakeLLM):
    """Holds every answer until the test opens the gate, so concurrent requests really overlap."""

    def __init__(self, fail_first: Exception | None = None) -> None:
        super().__init__()
        self.gate = asyncio.Event()
        self.fail_first = fail_first

    async def complete(self, system, messages):
        result = await super().complete(system, messages)  # records the call
        await self.gate.wait()
        if self.fail_first is not None and len(self.calls) == 1:
            raise self.fail_first
        return result


class GatedVerifier(FakeVerifier):
    """Holds every verdict until the test opens the gate, so a hit is still in flight when duplicates arrive."""

    def __init__(self) -> None:
        super().__init__(same_answer=True)
        self.gate = asyncio.Event()

    async def verify(self, new_prompt, cached_prompt, cached_response):
        verdict = await super().verify(new_prompt, cached_prompt, cached_response)
        await self.gate.wait()
        return verdict


async def run_together(cache, gated, requests, **kwargs):
    tasks = [asyncio.create_task(cache.complete(r, **kwargs)) for r in requests]
    await asyncio.sleep(0.05)  # let every task reach the gated call or the in-flight wait
    gated.gate.set()
    return await asyncio.gather(*tasks, return_exceptions=True)


async def test_concurrent_duplicates_call_the_model_once(redis):
    llm = GatedLLM()
    cache = make_cache(redis, llm)
    results = await run_together(cache, llm, [Q] * 5)

    assert len(llm.calls) == 1
    leaders = [r for r in results if not r.cached]
    followers = [r for r in results if r.coalesced]
    assert len(leaders) == 1 and len(followers) == 4
    assert {r.response for r in results} == {leaders[0].response}
    assert all(f.cost_usd == 0.0 and f.saved_usd == pytest.approx(EXPECTED_MISS_COST) for f in followers)
    assert all(f.entry_id == leaders[0].entry_id for f in followers)

    s = await cache.summary()
    assert (s["requests"], s["hits"], s["misses"], s["coalesced"]) == (5, 4, 1, 4)
    assert s["saved_usd"] == pytest.approx(4 * EXPECTED_MISS_COST)
    # Followers waited as long as the miss; they must not drag the hit-latency average up.
    assert s["avg_hit_latency_ms"] == 0.0
    assert cache._inflight == {}


async def test_followers_of_a_verified_hit_keep_how_it_matched(redis):
    llm = FakeLLM()
    cache = make_cache(redis, llm, verifier=GatedVerifier())
    await cache.complete(Q)  # seeds the cache
    results = await run_together(cache, cache.verifier, [PARAPHRASE] * 3)

    assert len(llm.calls) == 1 and len(cache.verifier.calls) == 1  # one check for three requests
    leader = next(r for r in results if not r.coalesced)
    followers = [r for r in results if r.coalesced]
    assert leader.cached and leader.verification == "passed" and len(followers) == 2
    for f in followers:
        assert (f.similarity, f.matched_prompt, f.verification) == (
            leader.similarity, Q[0]["content"], "passed")
        assert f.saved_usd == pytest.approx(leader.saved_usd)


async def test_a_stricter_threshold_is_not_merged_with_a_looser_one(redis):
    llm = FakeLLM()
    cache = make_cache(redis, llm, verifier=GatedVerifier())
    await cache.complete(Q)
    loose = asyncio.create_task(cache.complete(PARAPHRASE, threshold=0.8))
    strict = asyncio.create_task(cache.complete(PARAPHRASE, threshold=0.999))
    await asyncio.sleep(0.05)
    cache.verifier.gate.set()
    loose_result, strict_result = await asyncio.gather(loose, strict)
    assert loose_result.cached and not loose_result.coalesced
    assert not strict_result.cached and not strict_result.coalesced  # its own miss, not the loose hit
    assert len(llm.calls) == 2


async def test_different_prompts_are_not_merged(redis):
    llm = GatedLLM()
    cache = make_cache(redis, llm)
    results = await run_together(cache, llm, [Q, OTHER])
    assert len(llm.calls) == 2 and not any(r.coalesced for r in results)


async def test_surrounding_whitespace_still_merges(redis):
    llm = GatedLLM()
    cache = make_cache(redis, llm)
    results = await run_together(cache, llm, [Q, [{"role": "user", "content": "  Tell me the capital of France "}]])
    assert len(llm.calls) == 1 and sum(r.coalesced for r in results) == 1


async def test_bypass_cache_requests_are_not_merged(redis):
    llm = GatedLLM()
    cache = make_cache(redis, llm)
    results = await run_together(cache, llm, [Q, Q], bypass_cache=True)
    assert len(llm.calls) == 2 and not any(r.coalesced for r in results)


async def test_if_the_leader_fails_followers_try_themselves(redis):
    llm = GatedLLM(fail_first=TimeoutError("model timed out"))
    cache = make_cache(redis, llm)
    leader_result, *follower_results = await run_together(cache, llm, [Q] * 4)
    assert isinstance(leader_result, TimeoutError)  # the leader's own caller still sees its error
    # Each follower then goes on by itself, in parallel: no worse than without merging. One may
    # store its answer before another looks, so the later one can get an ordinary cache hit.
    assert all(not isinstance(r, Exception) and not r.coalesced for r in follower_results)
    assert 2 <= len(llm.calls) <= 4 and cache._inflight == {}


async def test_unshareable_answers_are_not_handed_to_followers(redis):
    llm = GatedLLM()
    llm.stop_reason = "max_tokens"  # truncated: not cached, so not shared either
    cache = make_cache(redis, llm)
    results = await run_together(cache, llm, [Q, Q])
    assert len(llm.calls) == 2 and not any(r.coalesced for r in results)


async def test_a_cancelled_leader_does_not_cancel_followers(redis):
    llm = GatedLLM()
    cache = make_cache(redis, llm)
    leader = asyncio.create_task(cache.complete(Q))
    await asyncio.sleep(0.05)
    follower = asyncio.create_task(cache.complete(Q))
    await asyncio.sleep(0.05)
    leader.cancel()  # e.g. the leader's client disconnected
    await asyncio.sleep(0.05)
    llm.gate.set()
    result = await follower
    assert not result.cached and not result.coalesced and len(llm.calls) == 2
    with pytest.raises(asyncio.CancelledError):
        await leader
    assert cache._inflight == {}


async def test_sequential_repeats_still_use_the_cache_not_the_inflight_map(cache, llm):
    await cache.complete(Q)
    hit = await cache.complete(Q)
    assert hit.cached and not hit.coalesced and hit.verification == "skipped_exact"
    assert cache._inflight == {}
