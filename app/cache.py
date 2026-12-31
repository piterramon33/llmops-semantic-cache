"""The semantic cache: exact repeat? -> embed -> search -> verify -> serve a hit, or call the model and store."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass

from .embeddings import Embedder
from .llm import LLMClient, LLMResult
from .store import CacheEntry, RedisStore
from .vector_index import VectorIndex
from .verifier import HitVerifier

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pricing:
    llm_input_per_mtok: float
    llm_output_per_mtok: float
    embedding_per_mtok: float
    verify_input_per_mtok: float = 0.0
    verify_output_per_mtok: float = 0.0

    def llm_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.llm_input_per_mtok + output_tokens * self.llm_output_per_mtok) / 1_000_000

    def embedding_cost(self, tokens: int) -> float:
        return tokens * self.embedding_per_mtok / 1_000_000

    def verify_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.verify_input_per_mtok + output_tokens * self.verify_output_per_mtok) / 1_000_000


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
    cost_usd: float  # what this request cost (LLM + embedding + hit verification)
    saved_usd: float  # LLM cost avoided by serving from cache
    latency_ms: float
    entry_id: int | None
    cache_error: str | None = None  # set when the cache was skipped because embeddings, Redis or the verifier failed
    # How a candidate hit was checked: "passed" (verifier said it answers the prompt), "skipped_exact"
    # (same prompt text, nothing to check), "rejected" (verifier said no, so the model answered), or None.
    verification: str | None = None
    # True when an identical request was already in flight and this one reused its answer.
    coalesced: bool = False


async def _run_to_completion(coro):
    """Await coro, letting it finish even if the caller is cancelled while it runs.

    The caller still sees the cancellation; the work goes on in the background. Its own errors are
    logged there rather than left as an unretrieved task exception.
    """
    task = asyncio.ensure_future(coro)

    def _log_error(t: asyncio.Task) -> None:
        if not t.cancelled() and t.exception() is not None:
            log.warning("finishing a request after its client left failed (%s)", t.exception())

    task.add_done_callback(_log_error)
    return await asyncio.shield(task)


def _shareable(result: CacheResult) -> bool:
    """Whether identical requests waiting on this one may take its answer as a hit.

    Only answers the cache would serve later count: hits, and finished misses the leader stored or
    tried to store (the store itself failing doesn't make the answer worse). A finished answer it
    chose not to store, such as one a fallback model completed after a refusal partway through a
    stream, is not shared either; each waiting request then asks the model itself.
    """
    if result.stop_reason != "end_turn":
        return False
    return result.cached or result.entry_id is not None or result.cache_error is not None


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
        verifier: HitVerifier | None = None,
    ) -> None:
        self.verifier = verifier
        self._inflight: dict[tuple[str, str, float], asyncio.Future] = {}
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
        found: list[tuple[int, bool]] = []
        async for entry in self.store.iter_entries():
            if entry.embedding is not None and entry.embedding.shape[0] == self.index.dim:
                self.index.add(entry.namespace, entry.id, entry.embedding)
                loaded += 1
            found.append((entry.id, entry.embedding is None))
            if len(found) >= 500:
                await self.store.track_existing(found)
                found = []
        await self.store.track_existing(found)
        return loaded

    async def prune_expired(self) -> int:
        """Drop from FAISS every entry whose Redis entry has expired or been evicted.

        Without this, an expired entry only leaves FAISS if a search ranks it above the threshold,
        so a long-running process would keep every vector it ever stored. Redis is asked first and
        nothing is removed if it fails. An id can't be in FAISS before its entry is in Redis
        (entries are saved before they are indexed) and ids are never reused, so a missing entry
        really is gone. Returns the number of vectors removed.

        Answers stored for exact repeats only are never in FAISS, so they are checked too: one that
        Redis evicted before its expiry time stops being counted here instead of at that time.
        """
        held = self.index.ids()
        every_id = [i for ids in held.values() for i in ids]
        indexed = set(every_id)
        every_id += [i for i in await self.store.exact_only_ids() if i not in indexed]
        alive = await self.store.existing(every_id)
        await self.store.forget([i for i in every_id if i not in alive])
        return sum(self.index.remove_many(ns, [i for i in ids if i not in alive]) for ns, ids in held.items())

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

    async def complete_stream(
        self,
        messages: list[dict],
        system: str | None = None,
        threshold: float | None = None,
        bypass_cache: bool = False,
    ) -> AsyncIterator[tuple[str, object]]:
        """Answer a request as it is written: yields ("start", {"cached": bool}), then
        ("delta", text) one or more times, then ("done", CacheResult).

        A miss streams Claude's text as it arrives. A hit, or a request that shares an identical
        in-flight request's answer, sends the whole answer in one delta. Errors are raised, as from
        complete(). Closing the generator early (the client went away) cancels the request: the
        model call stops and nothing is stored.
        """
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        task = asyncio.create_task(
            self.complete(messages, system, threshold, bypass_cache, on_text=queue.put_nowait)
        )
        task.add_done_callback(lambda _: queue.put_nowait(None))  # tells the loop below to stop
        started = False
        try:
            while (text := await queue.get()) is not None:
                if not started:
                    started = True
                    yield "start", {"cached": False}
                yield "delta", text
            result = task.result()  # raises the request's error, if any
            if not started:
                yield "start", {"cached": result.cached}
                if result.response:
                    yield "delta", result.response
            yield "done", result
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    async def complete(
        self,
        messages: list[dict],
        system: str | None = None,
        threshold: float | None = None,
        bypass_cache: bool = False,
        on_text: Callable[[str], None] | None = None,
    ) -> CacheResult:
        """Answer a request, merging identical requests that arrive while one is still in flight.

        Without this, N copies of a new prompt arriving together would each miss and each call the
        model. Now the first one (the leader) does the work and the others wait for its answer. The
        map is per process, like the FAISS index, which is why the service runs a single worker.

        With on_text, a miss streams the model's text to it as it is written; see complete_stream().
        """
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("messages must end with a user turn")
        if bypass_cache:
            return await self._complete(messages, system, threshold, bypass_cache, on_text)

        # The threshold is part of the key: a stricter request must not get an answer from a looser match.
        key = (
            cache_namespace(self.llm.model, system, messages[:-1]),
            messages[-1]["content"].strip(),
            self.threshold if threshold is None else threshold,
        )
        leader = self._inflight.get(key)
        if leader is not None:
            started = time.perf_counter()
            await asyncio.wait({leader})  # never raises the leader's error into this request
            shared = None if leader.cancelled() or leader.exception() else leader.result()
            if shared is not None and _shareable(shared):
                return await self._serve_shared(shared, messages[-1]["content"], started)
            # The leader failed or got an answer that isn't shareable (refusal, truncated): try ourselves.
            return await self._complete(messages, system, threshold, bypass_cache, on_text)

        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._inflight[key] = future
        try:
            result = await self._complete(messages, system, threshold, bypass_cache, on_text)
        except asyncio.CancelledError:
            future.cancel()
            raise
        except Exception as exc:
            future.set_exception(exc)
            future.exception()  # mark it retrieved, so asyncio doesn't warn when nobody was waiting
            raise
        else:
            future.set_result(result)
            return result
        finally:
            if self._inflight.get(key) is future:
                del self._inflight[key]

    async def _serve_shared(self, shared: CacheResult, prompt: str, started: float) -> CacheResult:
        """Return the answer an identical in-flight request just got, and count it as a hit.

        Its wait is about as long as the leader's, so it is kept out of hit latency, which would
        otherwise look like a miss whenever a burst of duplicates arrives.
        """
        if shared.cached:
            # The leader was itself a hit: pass on how it matched; its token counts aren't known here.
            saved, tokens = shared.saved_usd, 0
            similarity, matched, verification = shared.similarity, shared.matched_prompt, shared.verification
        else:
            saved = self.pricing.llm_cost(shared.input_tokens, shared.output_tokens)
            tokens = shared.input_tokens + shared.output_tokens
            similarity, matched, verification = 1.0, prompt, "skipped_exact"
        latency = (time.perf_counter() - started) * 1000
        await self._record(
            counters={"requests": 1, "lookups": 1, "hits": 1, "coalesced": 1},
            amounts={"saved_usd": saved, "tokens_saved": tokens},
            event={"hit": True, "similarity": similarity, "saved_usd": saved, "cost_usd": 0.0,
                   "latency_ms": round(latency, 1), "prompt": prompt[:120], "verification": verification,
                   "coalesced": True},
        )
        return CacheResult(
            response=shared.response, cached=True, similarity=similarity, matched_prompt=matched,
            model=shared.model, stop_reason="end_turn", input_tokens=0, output_tokens=0, cost_usd=0.0,
            saved_usd=saved, latency_ms=latency, entry_id=shared.entry_id, verification=verification,
            coalesced=True,
        )

    async def _complete(
        self,
        messages: list[dict],
        system: str | None,
        threshold: float | None,
        bypass_cache: bool,
        on_text: Callable[[str], None] | None = None,
    ) -> CacheResult:
        started = time.perf_counter()
        threshold = self.threshold if threshold is None else threshold
        prompt = messages[-1]["content"]
        namespace = cache_namespace(self.llm.model, system, messages[:-1])
        # The cache must never make the app less available than calling the model directly:
        # if embeddings or Redis fail, log it, skip the cache and answer from the model.
        cache_error: str | None = None
        # True once Redis has answered either lookup. Only these requests count towards the hit rate,
        # so a miss during an embedding outage counts just like the exact repeats served during it.
        looked_up = False

        # Step 00: an exact repeat (same prompt text in the same namespace) needs no embedding and no
        # check, so serve it straight from Redis. This also keeps repeats working when OpenAI is down.
        if not bypass_cache:
            try:
                exact = await self.store.get_exact(namespace, prompt)
                looked_up = True
            except Exception as exc:  # noqa: BLE001 - fall through to the semantic path
                exact = None
                log.warning("exact-match lookup failed (%s); trying the semantic path", exc)
            if exact is not None:
                return await self._serve_hit(exact, 1.0, prompt, started, embedding_cost=0.0, verify_cost=0.0,
                                             verification="skipped_exact")

        # Step 01: embed the prompt before it reaches the model.
        embedding = None
        try:
            embedding = await self.embedder.embed(prompt)
        except Exception as exc:  # noqa: BLE001 - any provider/network error degrades to a direct call
            cache_error = f"embedding failed: {type(exc).__name__}"
            log.warning("semantic cache unavailable (%s); calling the model directly", exc)
        embedding_cost = self.pricing.embedding_cost(embedding.tokens) if embedding else 0.0

        # Steps 02-03: search the cache; serve a hit above the threshold once the verifier agrees.
        verification: str | None = None
        verify_cost = 0.0
        if embedding is not None and not bypass_cache:
            try:
                match = await self.lookup(namespace, embedding.vector, threshold)
                looked_up = True
            except Exception as exc:  # noqa: BLE001
                match, cache_error = None, f"cache lookup failed: {type(exc).__name__}"
                log.warning("cache lookup failed (%s); calling the model directly", exc)
            if match is not None:
                match, verification, verify_cost, verify_error = await self._verify(prompt, *match)
                cache_error = cache_error or verify_error
            if match is not None:
                entry, score = match
                return await self._serve_hit(entry, score, prompt, started, embedding_cost, verify_cost, verification)

        # Step 04: miss -> call the model, then store embedding + response.
        # Model errors are not the cache's to hide: they propagate to the caller as they would without it.
        result = await self._call_model(system, messages, on_text)

        # The answer is complete and paid for, so storing and counting it runs to the end even
        # if the client goes away now: no Redis entry without its FAISS row, no uncounted spend.
        async def finish() -> CacheResult:
            nonlocal cache_error
            llm_cost = self.pricing.llm_cost(result.input_tokens, result.output_tokens)
            entry_id = None
            # Without an embedding (OpenAI down) the answer is still stored, for exact repeats only:
            # it goes to Redis with its exact-repeat key but not into FAISS.
            vector = embedding.vector if embedding is not None else None
            if result.stop_reason == "end_turn" and result.text.strip() and result.cacheable:
                try:
                    new_id = await self.store.next_id()
                    await self.store.save_entry(CacheEntry(
                        id=new_id, namespace=namespace, prompt=prompt, response=result.text, model=result.model,
                        input_tokens=result.input_tokens, output_tokens=result.output_tokens, cost_usd=llm_cost,
                        created_at=time.time(), embedding=vector,
                    ))
                    if vector is not None:
                        self.index.add(namespace, new_id, vector)
                    entry_id = new_id
                except Exception as exc:  # noqa: BLE001
                    cache_error = cache_error or f"cache store failed: {type(exc).__name__}"
                    log.warning("could not store the answer in the cache (%s)", exc)
            else:
                log.info("not caching response with stop_reason=%s cacheable=%s", result.stop_reason, result.cacheable)

            latency = (time.perf_counter() - started) * 1000
            cost = llm_cost + embedding_cost + verify_cost
            await self._record(
                counters={"requests": 1, "lookups": int(looked_up), "misses": 1, "bypassed": int(bypass_cache),
                          "not_stored": int(entry_id is None), "degraded": int(cache_error is not None),
                          "rejected": int(verification == "rejected")},
                amounts={"llm_spend_usd": llm_cost, "embedding_spend_usd": embedding_cost,
                         "verify_spend_usd": verify_cost, "miss_latency_ms_total": latency},
                event={"hit": False, "similarity": None, "saved_usd": 0.0, "cost_usd": cost,
                       "latency_ms": round(latency, 1), "prompt": prompt[:120], "cache_error": cache_error,
                       "verification": verification},
            )
            return CacheResult(
                response=result.text, cached=False, similarity=None, matched_prompt=None, model=result.model,
                stop_reason=result.stop_reason, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                cost_usd=cost, saved_usd=0.0, latency_ms=latency, entry_id=entry_id,
                cache_error=cache_error, verification=verification,
            )

        return await _run_to_completion(finish())

    async def _call_model(self, system: str | None, messages: list[dict],
                          on_text: Callable[[str], None] | None) -> LLMResult:
        """Step 04: ask the model, streaming its text to on_text when the client can stream."""
        stream = getattr(self.llm, "stream", None)
        if on_text is None or stream is None:
            return await self.llm.complete(system, messages)
        result: LLMResult | None = None
        async for item in stream(system, messages):
            if isinstance(item, LLMResult):
                result = item
            else:
                on_text(item)
        if result is None:
            raise RuntimeError("the model stream ended without a final message")
        return result

    async def _serve_hit(self, entry: CacheEntry, score: float, prompt: str, started: float,
                         embedding_cost: float, verify_cost: float, verification: str | None) -> CacheResult:
        """Step 03: return the cached answer and record the hit."""
        saved = entry.cost_usd
        latency = (time.perf_counter() - started) * 1000
        await self._safely(self.store.record_entry_hit(entry.id))
        await self._record(
            counters={"requests": 1, "lookups": 1, "hits": 1},
            amounts={
                "saved_usd": saved,
                "embedding_spend_usd": embedding_cost,
                "verify_spend_usd": verify_cost,
                "tokens_saved": entry.input_tokens + entry.output_tokens,
                "hit_latency_ms_total": latency,
            },
            event={"hit": True, "similarity": round(score, 4), "saved_usd": saved,
                   "cost_usd": embedding_cost + verify_cost, "latency_ms": round(latency, 1),
                   "prompt": prompt[:120], "verification": verification},
        )
        return CacheResult(
            response=entry.response, cached=True, similarity=score, matched_prompt=entry.prompt,
            model=entry.model, stop_reason="end_turn", input_tokens=0, output_tokens=0,
            cost_usd=embedding_cost + verify_cost, saved_usd=saved, latency_ms=latency, entry_id=entry.id,
            verification=verification,
        )

    async def _verify(self, prompt: str, entry: CacheEntry, score: float):
        """Step 03b: ask the verifier whether the cached answer really answers this prompt.

        Returns (match or None, verification label, verifier cost, error). A verifier that fails
        never serves the candidate: the model answers instead, so a wrong answer is never returned.
        """
        if self.verifier is None:
            return (entry, score), None, 0.0, None
        if entry.prompt.strip() == prompt.strip():
            return (entry, score), "skipped_exact", 0.0, None
        try:
            verdict = await self.verifier.verify(prompt, entry.prompt, entry.response)
        except Exception as exc:  # noqa: BLE001
            log.warning("hit verification failed (%s); calling the model directly", exc)
            return None, None, 0.0, f"hit verification failed: {type(exc).__name__}"
        cost = self.pricing.verify_cost(verdict.input_tokens, verdict.output_tokens)
        if verdict.same_answer:
            return (entry, score), "passed", cost, None
        log.info("verifier rejected a %.3f match (entry %d); calling the model", score, entry.id)
        return None, "rejected", cost, None

    @staticmethod
    async def _safely(awaitable) -> None:
        """Run a best-effort cache write; a failure is logged, never raised to the caller."""
        try:
            await awaitable
        except Exception as exc:  # noqa: BLE001
            log.warning("cache bookkeeping failed (%s)", exc)

    async def _record(self, counters: dict[str, int], amounts: dict[str, float], event: dict) -> None:
        await self._safely(self.store.record_event(counters, amounts, event))

    async def summary(self) -> dict:
        """Step 05: numbers for the dashboard."""
        m = await self.store.metrics()
        stored, exact_only = await self.store.count_entries()
        requests, hits, misses, lookups = m["requests"], m["hits"], m["misses"], m["lookups"]
        return {
            "requests": int(requests),
            "hits": int(hits),
            "misses": int(misses),
            "degraded": int(m["degraded"]),
            "rejected": int(m["rejected"]),
            "coalesced": int(m["coalesced"]),
            "hit_rate": hits / lookups if lookups else 0.0,
            "saved_usd": m["saved_usd"],
            "llm_spend_usd": m["llm_spend_usd"],
            "embedding_spend_usd": m["embedding_spend_usd"],
            "verify_spend_usd": m["verify_spend_usd"],
            "net_saved_usd": m["saved_usd"] - m["embedding_spend_usd"] - m["verify_spend_usd"],
            "tokens_saved": int(m["tokens_saved"]),
            # Shared in-flight hits record no latency (see _serve_shared), so leave them out of the count.
            "avg_hit_latency_ms": m["hit_latency_ms_total"] / served if (served := hits - m["coalesced"]) else 0.0,
            "avg_miss_latency_ms": m["miss_latency_ms_total"] / misses if misses else 0.0,
            "not_stored": int(m["not_stored"]),
            "cache_entries": stored,
            "exact_only_entries": exact_only,
            "threshold": self.threshold,
            "model": self.llm.model,
        }
