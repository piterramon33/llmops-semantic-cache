"""Step 03b: a semantic hit is served only after the verifier agrees it answers the new prompt."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.verifier import SCHEMA, ClaudeVerifier, VerificationError

from .conftest import EXPECTED_MISS_COST, EXPECTED_VERIFY_COST, FakeVerifier, make_cache

Q = [{"role": "user", "content": "Tell me the capital of France"}]
PARAPHRASE = [{"role": "user", "content": "tell me the capital of France please"}]


async def test_verified_paraphrase_is_served_and_the_check_is_priced(redis, llm):
    verifier = FakeVerifier(same_answer=True)
    cache = make_cache(redis, llm, verifier=verifier)
    await cache.complete(Q)
    hit = await cache.complete(PARAPHRASE)
    assert hit.cached and hit.verification == "passed" and len(llm.calls) == 1
    assert verifier.calls == [(PARAPHRASE[0]["content"], Q[0]["content"], "answer #1 to: Tell me the capital of France")]
    assert hit.cost_usd == pytest.approx(EXPECTED_VERIFY_COST)

    s = await cache.summary()
    assert s["verify_spend_usd"] == pytest.approx(EXPECTED_VERIFY_COST)
    assert s["net_saved_usd"] == pytest.approx(EXPECTED_MISS_COST - EXPECTED_VERIFY_COST)
    assert s["rejected"] == 0


async def test_rejected_match_goes_to_the_model_and_is_counted(redis, llm):
    verifier = FakeVerifier(same_answer=False)
    cache = make_cache(redis, llm, verifier=verifier)
    await cache.complete(Q)
    result = await cache.complete(PARAPHRASE)
    assert not result.cached and result.verification == "rejected" and len(llm.calls) == 2
    assert result.response.startswith("answer #2") and result.cache_error is None
    assert result.entry_id is not None  # the new answer is stored for this wording
    assert result.cost_usd == pytest.approx(EXPECTED_MISS_COST + EXPECTED_VERIFY_COST)

    s = await cache.summary()
    assert (s["hits"], s["misses"], s["rejected"], s["degraded"]) == (0, 2, 1, 0)
    assert s["hit_rate"] == 0.0  # the rejected lookup counts as a lookup that missed
    assert (await cache.store.events())[0]["verification"] == "rejected"


async def test_exact_repeat_skips_the_verifier(redis, llm):
    verifier = FakeVerifier(same_answer=False)  # would reject, but must not be asked
    cache = make_cache(redis, llm, verifier=verifier)
    await cache.complete(Q)
    hit = await cache.complete(Q)
    assert hit.cached and hit.verification == "skipped_exact" and verifier.calls == []
    assert hit.cost_usd == 0.0


async def test_verifier_failure_never_serves_the_candidate(redis, llm):
    verifier = FakeVerifier(error=TimeoutError("verifier timed out"))
    cache = make_cache(redis, llm, verifier=verifier)
    await cache.complete(Q)
    result = await cache.complete(PARAPHRASE)
    assert not result.cached and len(llm.calls) == 2
    assert result.cache_error == "hit verification failed: TimeoutError"
    assert (await cache.summary())["degraded"] == 1


async def test_without_a_verifier_hits_are_served_on_similarity_alone(cache, llm):
    await cache.complete(Q)
    hit = await cache.complete(PARAPHRASE)
    assert hit.cached and hit.verification is None


def test_api_reports_the_verification(redis, llm):
    cache = make_cache(redis, llm, verifier=FakeVerifier(same_answer=False))
    with TestClient(create_app(cache)) as client:
        client.post("/v1/chat", json={"prompt": Q[0]["content"]})
        body = client.post("/v1/chat", json={"prompt": PARAPHRASE[0]["content"]}).json()
        assert body["cached"] is False and body["verification"] == "rejected"
        assert client.get("/api/metrics").json()["summary"]["rejected"] == 1


# --- ClaudeVerifier: request shape and parsing -------------------------------------------

class FakeMessagesAPI:
    def __init__(self, text='{"same_answer": false}', stop_reason="end_turn"):
        self.text, self.stop_reason, self.kwargs = text, stop_reason, None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=300, output_tokens=8),
        )


def make_verifier(api) -> ClaudeVerifier:
    return ClaudeVerifier("claude-haiku-5-5", "low", client=SimpleNamespace(messages=api))


async def test_claude_verifier_request_shape_and_verdict():
    api = FakeMessagesAPI('{"same_answer": false}')
    verdict = await make_verifier(api).verify("drawbacks of X?", "benefits of X?", "X is fast.")
    assert verdict.same_answer is False and (verdict.input_tokens, verdict.output_tokens) == (300, 8)
    assert api.kwargs["model"] == "claude-haiku-5-5"
    assert api.kwargs["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}
    content = api.kwargs["messages"][0]["content"]
    assert "<new_question>\ndrawbacks of X?" in content and "<cached_answer>\nX is fast." in content
    assert "temperature" not in api.kwargs and "thinking" not in api.kwargs


@pytest.mark.parametrize("text,stop_reason", [
    ('{"same_answer": true}', "max_tokens"),  # truncated
    ('{"same_answer": true}', "refusal"),
    ("not json", "end_turn"),
    ('{"same_answer": "yes"}', "end_turn"),
    ("{}", "end_turn"),
])
async def test_claude_verifier_raises_without_a_clean_verdict(text, stop_reason):
    with pytest.raises(VerificationError):
        await make_verifier(FakeMessagesAPI(text, stop_reason)).verify("a", "b", "c")
