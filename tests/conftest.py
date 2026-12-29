from __future__ import annotations

import fakeredis
import pytest

from app.cache import Pricing, SemanticCache
from app.config import get_settings
from app.embeddings import HashingEmbedder
from app.llm import LLMResult
from app.store import RedisStore
from app.vector_index import VectorIndex
from app.verifier import Verdict


@pytest.fixture(autouse=True)
def no_api_key_from_env_file(monkeypatch):
    """A CACHE_API_KEY in a developer's .env must not make the API tests answer 401.
    The environment wins over .env; tests that want a key pass api_key= or set it themselves."""
    monkeypatch.setenv("CACHE_API_KEY", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class FakeLLM:
    """Stands in for Claude: records calls and returns a canned answer."""

    def __init__(self, model: str = "claude-opus-5-5") -> None:
        self.model = model
        self.calls: list[tuple[str | None, list[dict]]] = []
        self.stop_reason = "end_turn"
        self.text = None

    async def complete(self, system, messages):
        self.calls.append((system, messages))
        text = self.text if self.text is not None else f"answer #{len(self.calls)} to: {messages[-1]['content']}"
        return LLMResult(text=text, model=self.model, stop_reason=self.stop_reason,
                         input_tokens=1_000, output_tokens=500)


class FakeVerifier:
    """Stands in for the Haiku hit verifier: records calls and returns a fixed verdict (or raises)."""

    model = "claude-haiku-5-5"

    def __init__(self, same_answer: bool = True, error: Exception | None = None) -> None:
        self.same_answer = same_answer
        self.error = error
        self.calls: list[tuple[str, str, str]] = []

    async def verify(self, new_prompt, cached_prompt, cached_response):
        self.calls.append((new_prompt, cached_prompt, cached_response))
        if self.error is not None:
            raise self.error
        return Verdict(same_answer=self.same_answer, input_tokens=2_000, output_tokens=100)


PRICING = Pricing(llm_input_per_mtok=4.0, llm_output_per_mtok=20.0, embedding_per_mtok=0.0,
                  verify_input_per_mtok=0.10, verify_output_per_mtok=0.50)
EXPECTED_MISS_COST = (1_000 * 4.0 + 500 * 20.0) / 1_000_000  # $0.014
EXPECTED_VERIFY_COST = (2_000 * 0.10 + 100 * 0.50) / 1_000_000  # $0.00025


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis()


@pytest.fixture
def llm():
    return FakeLLM()


def make_cache(redis, llm, threshold=0.8, ttl=0, verifier=None) -> SemanticCache:
    embedder = HashingEmbedder()
    return SemanticCache(
        embedder=embedder,
        index=VectorIndex(embedder.dim),
        store=RedisStore(redis, prefix="test", ttl_seconds=ttl),
        llm=llm,
        pricing=PRICING,
        threshold=threshold,
        verifier=verifier,
    )


@pytest.fixture
def cache(redis, llm) -> SemanticCache:
    return make_cache(redis, llm)
