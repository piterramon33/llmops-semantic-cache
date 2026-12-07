"""The semantic cache: embed -> search -> serve a hit, or call the model and store the answer."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass

from .embeddings import Embedder
from .llm import LLMClient
from .store import CacheEntry, RedisStore
from .vector_index import VectorIndex

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pricing:
    llm_input_per_mtok: float
    llm_output_per_mtok: float
    embedding_per_mtok: float

    def llm_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.llm_input_per_mtok + output_tokens * self.llm_output_per_mtok) / 1_000_000

    def embedding_cost(self, tokens: int) -> float:
        return tokens * self.embedding_per_mtok / 1_000_000


@dataclass
class CacheResult:
    response: str
    cached: bool
    similarity: float | None
    matched_prompt: str | None
    model: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float  # what this request cost (LLM + embedding)
    saved_usd: float  # LLM cost avoided by serving from cache
    latency_ms: float
    entry_id: int | None


def cache_namespace(model: str, system: str | None, history: list[dict]) -> str:
    """Two prompts may only match when model, system prompt and earlier turns are identical."""
    payload = json.dumps({"model": model, "system": system or "", "history": history}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


class SemanticCache:
    def __init__(
        self,
        embedder: Embedder,
        index: VectorIndex,
        store: RedisStore,
        llm: LLMClient,
        pricing: Pricing,
        threshold: float = 0.92,
        top_k: int = 5,
    ) -> None:
        self.embedder = embedder
        self.index = index
        self.store = store
        self.llm = llm
        self.pricing = pricing
        self.threshold = threshold
        self.top_k = top_k

    async def rebuild_index(self) -> int:
        """Load every unexpired entry from Redis into FAISS. Returns the number loaded."""
        self.index.clear()
        loaded = 0
        async for entry in self.store.iter_entries():
            if entry.embedding is not None and entry.embedding.shape[0] == self.index.dim:
                self.index.add(entry.namespace, entry.id, entry.embedding)
                loaded += 1
        return loaded

    async def clear(self) -> int:
        self.index.clear()
        return await self.store.clear_entries()

    async def lookup(self, namespace: str, vector, threshold: float) -> tuple[CacheEntry, float] | None:
        """Step 02/03: best cached neighbour at or above the threshold, skipping expired entries."""
        for entry_id, score in self.index.search(namespace, vector, self.top_k):
            if score < threshold:
                return None  # results are sorted, nothing better follows
            entry = await self.store.get_entry(entry_id)
            if entry is None:  # expired in Redis: drop it from FAISS too
                self.index.remove(namespace, entry_id)
                continue
            return entry, score
        return None

    async def complete(
        self,
        messages: list[dict],
        system: str | None = None,
        threshold: float | None = None,
        bypass_cache: bool = False,
    ) -> CacheResult:
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("messages must end with a user turn")

        started = time.perf_counter()
        threshold = self.threshold if threshold is None else threshold
        prompt = messages[-1]["content"]
        namespace = cache_namespace(self.llm.model, system, messages[:-1])

        # Step 01: embed the prompt before it reaches the model.
        embedding = await self.embedder.embed(prompt)
        embedding_cost = self.pricing.embedding_cost(embedding.tokens)

        # Steps 02-03: search the cache; serve a hit above the threshold.
        if not bypass_cache:
            match = await self.lookup(namespace, embedding.vector, threshold)
            if match is not None:
                entry, score = match
                saved = entry.cost_usd
                latency = (time.perf_counter() - started) * 1000
                await self.store.record_entry_hit(entry.id)
                await self.store.record_event(
                    counters={"requests": 1, "hits": 1},
                    amounts={
                        "saved_usd": saved,
                        "embedding_spend_usd": embedding_cost,
                        "tokens_saved": entry.input_tokens + entry.output_tokens,
                        "hit_latency_ms_total": latency,
                    },
                    event={"hit": True, "similarity": round(score, 4), "saved_usd": saved,
                           "cost_usd": embedding_cost, "latency_ms": round(latency, 1), "prompt": prompt[:120]},
                )
                return CacheResult(
                    response=entry.response, cached=True, similarity=score, matched_prompt=entry.prompt,
                    model=entry.model, stop_reason="end_turn", input_tokens=0, output_tokens=0,
                    cost_usd=embedding_cost, saved_usd=saved, latency_ms=latency, entry_id=entry.id,
                )

        # Step 04: miss -> call the model, then store embedding + response.
        result = await self.llm.complete(system, messages)
        llm_cost = self.pricing.llm_cost(result.input_tokens, result.output_tokens)
        entry_id = None
        storable = result.stop_reason == "end_turn" and bool(result.text.strip())
        if storable:
            entry_id = await self.store.next_id()
            await self.store.save_entry(CacheEntry(
                id=entry_id, namespace=namespace, prompt=prompt, response=result.text, model=result.model,
                input_tokens=result.input_tokens, output_tokens=result.output_tokens, cost_usd=llm_cost,
                created_at=time.time(), embedding=embedding.vector,
            ))
            self.index.add(namespace, entry_id, embedding.vector)
        else:
            log.info("not caching response with stop_reason=%s", result.stop_reason)

        latency = (time.perf_counter() - started) * 1000
        await self.store.record_event(
            counters={"requests": 1, "misses": 1, "bypassed": int(bypass_cache), "not_stored": int(not storable)},
            amounts={"llm_spend_usd": llm_cost, "embedding_spend_usd": embedding_cost, "miss_latency_ms_total": latency},
            event={"hit": False, "similarity": None, "saved_usd": 0.0, "cost_usd": llm_cost + embedding_cost,
                   "latency_ms": round(latency, 1), "prompt": prompt[:120]},
        )
        return CacheResult(
            response=result.text, cached=False, similarity=None, matched_prompt=None, model=result.model,
            stop_reason=result.stop_reason, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
            cost_usd=llm_cost + embedding_cost, saved_usd=0.0, latency_ms=latency, entry_id=entry_id,
        )

    async def summary(self) -> dict:
        """Step 05: numbers for the dashboard."""
        m = await self.store.metrics()
        requests, hits, misses = m["requests"], m["hits"], m["misses"]
        lookups = requests - m["bypassed"]
        return {
            "requests": int(requests),
            "hits": int(hits),
            "misses": int(misses),
            "hit_rate": hits / lookups if lookups else 0.0,
            "saved_usd": m["saved_usd"],
            "llm_spend_usd": m["llm_spend_usd"],
            "embedding_spend_usd": m["embedding_spend_usd"],
            "net_saved_usd": m["saved_usd"] - m["embedding_spend_usd"],
            "tokens_saved": int(m["tokens_saved"]),
            "avg_hit_latency_ms": m["hit_latency_ms_total"] / hits if hits else 0.0,
            "avg_miss_latency_ms": m["miss_latency_ms_total"] / misses if misses else 0.0,
            "not_stored": int(m["not_stored"]),
            "cache_entries": self.index.size,
            "threshold": self.threshold,
            "model": self.llm.model,
        }
