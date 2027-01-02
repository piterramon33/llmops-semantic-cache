"""Redis persistence: cached entries (source of truth for the FAISS index) and metrics.

Key layout (prefix defaults to "semcache"):
    {p}:entry:{id}   hash   namespace, prompt, response, embedding (float32 bytes; absent when the
                            answer was stored while embeddings were down), token usage, cost
    {p}:exact:{namespace}:{sha256(prompt)}
                     string entry id, same TTL as the entry: serves exact repeats without an embedding
    {p}:entries      zset   entry id -> expiry time, to count live entries without scanning
    {p}:exact_only   zset   the same, for entries stored without an embedding
    {p}:next_id      int    entry id sequence
    {p}:metrics      hash   counters for the dashboard
    {p}:events       list   most recent request events (JSON), newest first
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import AsyncIterator

import numpy as np
from redis.asyncio import Redis

COUNTERS = ("requests", "lookups", "hits", "misses", "bypassed", "not_stored", "degraded", "rejected", "coalesced",
            "rate_limited")
AMOUNTS = (
    "saved_usd",
    "llm_spend_usd",
    "embedding_spend_usd",
    "verify_spend_usd",
    "tokens_saved",
    "hit_latency_ms_total",
    "miss_latency_ms_total",
)


@dataclass
class CacheEntry:
    id: int
    namespace: str
    prompt: str
    response: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    created_at: float
    embedding: np.ndarray | None = None


def _s(value: bytes | str | None) -> str:
    if value is None:
        return ""
    return value.decode() if isinstance(value, bytes) else value


class RedisStore:
    def __init__(self, redis: Redis, prefix: str = "semcache", ttl_seconds: int = 0, max_events: int = 200) -> None:
        self.redis = redis
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds
        self.max_events = max_events

    def _key(self, *parts: object) -> str:
        return ":".join([self.prefix, *map(str, parts)])

    # --- entries ------------------------------------------------------------
    async def next_id(self) -> int:
        return int(await self.redis.incr(self._key("next_id")))

    async def save_entry(self, entry: CacheEntry) -> None:
        """Store an entry and its exact-repeat key. An entry saved while embeddings were down has no
        embedding: it serves exact repeats only and is left out of FAISS."""
        key = self._key("entry", entry.id)
        mapping = {
            "namespace": entry.namespace,
            "prompt": entry.prompt,
            "response": entry.response,
            "model": entry.model,
            "input_tokens": entry.input_tokens,
            "output_tokens": entry.output_tokens,
            "cost_usd": entry.cost_usd,
            "created_at": entry.created_at,
            "hits": 0,
        }
        if entry.embedding is not None:
            mapping["embedding"] = np.asarray(entry.embedding, dtype=np.float32).tobytes()
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping=mapping)
            pipe.set(self._exact_key(entry.namespace, entry.prompt), entry.id)
            expires = entry.created_at + self.ttl_seconds if self.ttl_seconds > 0 else float("inf")
            self._track(pipe, entry.id, expires, exact_only=entry.embedding is None)
            if self.ttl_seconds > 0:
                pipe.expire(key, self.ttl_seconds)
                pipe.expire(self._exact_key(entry.namespace, entry.prompt), self.ttl_seconds)
            await pipe.execute()

    def _track(self, pipe, entry_id: int, expires: float, exact_only: bool) -> None:
        """Index an entry by expiry time so entries can be counted without scanning Redis.
        One saved while embeddings were down is also tracked as exact-repeat only."""
        pipe.zadd(self._key("entries"), {str(entry_id): expires})
        if exact_only:
            pipe.zadd(self._key("exact_only"), {str(entry_id): expires})

    async def track_existing(self, entries: list[tuple[int, bool]]) -> None:
        """Track (id, exact_only) entries already in Redis, such as ones saved before counting
        existed. Their expiry comes from Redis, since the TTL setting may have changed since."""
        if not entries:
            return
        async with self.redis.pipeline(transaction=False) as pipe:
            for entry_id, _ in entries:
                pipe.ttl(self._key("entry", entry_id))
            ttls = await pipe.execute()
        now = time.time()
        async with self.redis.pipeline(transaction=False) as pipe:
            for (entry_id, exact_only), ttl in zip(entries, ttls):
                if ttl != -2:  # -2: already gone, -1: never expires
                    self._track(pipe, entry_id, float("inf") if ttl == -1 else now + ttl, exact_only)
            await pipe.execute()

    async def forget(self, entry_ids: list[int]) -> None:
        """Stop counting entries found gone before their expiry time (evicted or deleted)."""
        if entry_ids:
            members = [str(i) for i in entry_ids]
            async with self.redis.pipeline(transaction=False) as pipe:
                pipe.zrem(self._key("entries"), *members)
                pipe.zrem(self._key("exact_only"), *members)
                await pipe.execute()

    async def count_entries(self) -> tuple[int, int]:
        """(stored entries, of which exact-repeat only), leaving out expired ones."""
        now = time.time()
        async with self.redis.pipeline(transaction=True) as pipe:
            for name in ("entries", "exact_only"):
                pipe.zremrangebyscore(self._key(name), "-inf", now)
                pipe.zcard(self._key(name))
            _, total, _, exact_only = await pipe.execute()
        return int(total), int(exact_only)

    async def exact_only_ids(self) -> list[int]:
        """Ids counted as exact-repeat only and not yet past their expiry time. FAISS never holds
        these, so the periodic sweep asks Redis about them separately."""
        members = await self.redis.zrangebyscore(self._key("exact_only"), time.time(), "+inf")
        return [int(_s(m)) for m in members]

    def _exact_key(self, namespace: str, prompt: str) -> str:
        digest = hashlib.sha256(prompt.strip().encode()).hexdigest()[:32]
        return self._key("exact", namespace, digest)

    async def get_exact(self, namespace: str, prompt: str) -> CacheEntry | None:
        """The entry stored for exactly this prompt (surrounding whitespace ignored) in this namespace."""
        raw_id = await self.redis.get(self._exact_key(namespace, prompt))
        if raw_id is None:
            return None
        entry_id = int(_s(raw_id))
        entry = await self.get_entry(entry_id)
        if entry is None:
            # The key outlived its entry, so Redis evicted or deleted the entry early. Stop counting
            # it now rather than at its expiry time. (Saves write both in one transaction.)
            await self.forget([entry_id])
            return None
        if entry.namespace != namespace or entry.prompt.strip() != prompt.strip():
            return None  # (vanishingly unlikely) a hash collision
        return entry

    async def get_entry(self, entry_id: int, with_embedding: bool = False) -> CacheEntry | None:
        raw = await self.redis.hgetall(self._key("entry", entry_id))
        if not raw:
            return None
        return self._decode(entry_id, raw, with_embedding)

    async def existing(self, entry_ids: list[int], batch: int = 1000) -> set[int]:
        """The ids among entry_ids whose entry is still in Redis (not expired or evicted).
        Raises on a Redis error rather than guessing, so a caller never drops live entries."""
        alive: set[int] = set()
        for start in range(0, len(entry_ids), batch):
            chunk = entry_ids[start:start + batch]
            async with self.redis.pipeline(transaction=False) as pipe:
                for entry_id in chunk:
                    pipe.exists(self._key("entry", entry_id))
                found = await pipe.execute()
            alive.update(entry_id for entry_id, hit in zip(chunk, found) if hit)
        return alive

    async def record_entry_hit(self, entry_id: int) -> None:
        await self.redis.hincrby(self._key("entry", entry_id), "hits", 1)

    async def iter_entries(self) -> AsyncIterator[CacheEntry]:
        """Yield every live entry with its embedding (used to rebuild FAISS at startup)."""
        prefix = self._key("entry", "")
        async for key in self.redis.scan_iter(match=prefix + "*", count=500):
            entry_id = int(_s(key)[len(prefix):])
            raw = await self.redis.hgetall(key)
            if raw:
                yield self._decode(entry_id, raw, with_embedding=True)

    async def clear_entries(self) -> int:
        deleted = 0
        async for key in self.redis.scan_iter(match=self._key("entry", "*"), count=500):
            deleted += await self.redis.delete(key)
        async for key in self.redis.scan_iter(match=self._key("exact", "*"), count=500):
            await self.redis.delete(key)
        await self.redis.delete(self._key("entries"), self._key("exact_only"))
        return deleted

    @staticmethod
    def _decode(entry_id: int, raw: dict, with_embedding: bool) -> CacheEntry:
        get = lambda name: raw.get(name.encode()) if name.encode() in raw else raw.get(name)  # noqa: E731
        embedding = None
        if with_embedding and get("embedding") is not None:
            embedding = np.frombuffer(get("embedding"), dtype=np.float32).copy()
        return CacheEntry(
            id=entry_id,
            namespace=_s(get("namespace")),
            prompt=_s(get("prompt")),
            response=_s(get("response")),
            model=_s(get("model")),
            input_tokens=int(_s(get("input_tokens")) or 0),
            output_tokens=int(_s(get("output_tokens")) or 0),
            cost_usd=float(_s(get("cost_usd")) or 0.0),
            created_at=float(_s(get("created_at")) or 0.0),
            embedding=embedding,
        )

    # --- rate limit ---------------------------------------------------------
    async def count_request(self, client: str, window_seconds: int = 60) -> tuple[int, int]:
        """Count one request from `client` in the current fixed window.

        Returns the requests counted so far in the window, this one included, and the seconds left
        until the window ends. The counter lives in Redis, so every replica shares it.
        """
        now = time.time()
        window = int(now // window_seconds)
        key = self._key("ratelimit", client, window)
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, window_seconds + 5)  # the window's key goes away on its own
            count, _ = await pipe.execute()
        return int(count), max(1, math.ceil((window + 1) * window_seconds - now))

    async def record_rate_limited(self) -> None:
        await self.redis.hincrby(self._key("metrics"), "rate_limited", 1)

    # --- metrics ------------------------------------------------------------
    async def record_event(self, counters: dict[str, int], amounts: dict[str, float], event: dict) -> None:
        key = self._key("metrics")
        async with self.redis.pipeline(transaction=True) as pipe:
            for name, value in counters.items():
                pipe.hincrby(key, name, value)
            for name, value in amounts.items():
                if value:
                    pipe.hincrbyfloat(key, name, value)
            pipe.lpush(self._key("events"), json.dumps({"ts": time.time(), **event}))
            pipe.ltrim(self._key("events"), 0, self.max_events - 1)
            await pipe.execute()

    async def metrics(self) -> dict[str, float]:
        raw = await self.redis.hgetall(self._key("metrics"))
        values = {_s(k): float(_s(v)) for k, v in raw.items()}
        return {name: values.get(name, 0.0) for name in (*COUNTERS, *AMOUNTS)}

    async def events(self, limit: int = 200) -> list[dict]:
        raw = await self.redis.lrange(self._key("events"), 0, limit - 1)
        return [json.loads(_s(item)) for item in raw]

    async def reset_metrics(self) -> None:
        await self.redis.delete(self._key("metrics"), self._key("events"))
