from __future__ import annotations

import fakeredis
import pytest

from app.cache import Pricing, SemanticCache
from app.embeddings import HashingEmbedder
from app.llm import LLMResult
from app.store import RedisStore
from app.vector_index import VectorIndex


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


PRICING = Pricing(llm_input_per_mtok=4.0, llm_output_per_mtok=20.0, embedding_per_mtok=0.0)
EXPECTED_MISS_COST = (1_000 * 4.0 + 500 * 20.0) / 1_000_000  # $0.014


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis()


@pytest.fixture
def llm():
    return FakeLLM()


def make_cache(redis, llm, threshold=0.8, ttl=0) -> SemanticCache:
    embedder = HashingEmbedder()
    return SemanticCache(
        embedder=embedder,
        index=VectorIndex(embedder.dim),
        store=RedisStore(redis, prefix="test", ttl_seconds=ttl),
        llm=llm,
        pricing=PRICING,
        threshold=threshold,
    )


@pytest.fixture
def cache(redis, llm) -> SemanticCache:
    return make_cache(redis, llm)
