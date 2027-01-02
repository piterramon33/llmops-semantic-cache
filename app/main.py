"""FastAPI gateway: POST /v1/chat goes through the semantic cache; /dashboard shows the savings."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, model_validator

from . import prometheus
from .cache import CacheResult, Pricing, SemanticCache
from .config import Settings, get_settings

log = logging.getLogger("semcache")
STATIC = Path(__file__).parent / "static"


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    prompt: str | None = Field(default=None, description="Shortcut for a single user message")
    messages: list[Message] | None = None
    system: str | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0, description="Override the similarity threshold")
    bypass_cache: bool = False
    stream: bool = Field(default=False, description="Send the answer as server-sent events while it is written")

    @model_validator(mode="after")
    def _one_input(self) -> "ChatRequest":
        if (self.prompt is None) == (self.messages is None):
            raise ValueError("send exactly one of 'prompt' or 'messages'")
        if self.messages is not None and (not self.messages or self.messages[-1].role != "user"):
            raise ValueError("'messages' must end with a user turn")
        return self

    def as_messages(self) -> list[dict]:
        if self.prompt is not None:
            return [{"role": "user", "content": self.prompt}]
        return [m.model_dump() for m in self.messages or []]


def build_cache(settings: Settings) -> SemanticCache:
    from redis.asyncio import Redis

    from .embeddings import HashingEmbedder, OpenAIEmbedder
    from .llm import ClaudeClient
    from .store import RedisStore
    from .vector_index import VectorIndex
    from .verifier import ClaudeVerifier

    if settings.embedder == "hashing":
        embedder = HashingEmbedder()
    else:
        embedder = OpenAIEmbedder(settings.embedding_model, settings.embedding_dim, settings.embedding_price_per_mtok)
    store = RedisStore(
        Redis.from_url(settings.redis_url), settings.redis_prefix, settings.cache_ttl_seconds, settings.recent_events
    )
    return SemanticCache(
        embedder=embedder,
        index=VectorIndex(embedder.dim, settings.faiss_threads),
        store=store,
        llm=ClaudeClient(settings.claude_model, settings.claude_effort, settings.claude_max_tokens),
        pricing=Pricing(
            settings.llm_input_price_per_mtok,
            settings.llm_output_price_per_mtok,
            embedder.price_per_mtok,
            settings.verifier_input_price_per_mtok,
            settings.verifier_output_price_per_mtok,
        ),
        threshold=settings.similarity_threshold,
        verifier=ClaudeVerifier(settings.verifier_model, settings.verifier_effort) if settings.verify_hits else None,
    )


async def prune_periodically(cache: SemanticCache, interval: float) -> None:
    """Keep FAISS in step with Redis TTLs. A failed sweep is logged and retried next time."""
    while True:
        await asyncio.sleep(interval)
        try:
            removed = await cache.prune_expired()
        except Exception as exc:  # noqa: BLE001 - the loop must outlive a Redis blip
            log.warning("pruning expired entries failed (%s); will retry", exc)
        else:
            if removed:
                log.info("dropped %d expired entries from the index", removed)


def sse(event: str, data) -> str:
    """One server-sent event. The data is JSON, so newlines in the text can't break the framing."""
    if event == "delta":
        data = {"text": data}
    return f"event: {event}\ndata: {json.dumps(jsonable_encoder(data), ensure_ascii=False)}\n\n"


async def _stream_chat(events: AsyncIterator[tuple[str, object]]) -> StreamingResponse:
    """Answer POST /v1/chat with stream: true as server-sent events: start, delta..., done.

    The first event is read before the response starts, so a bad request still gets a 422 and a
    model error before any text gets the same error status as without streaming. A model error
    after text has gone out can no longer change the status, so it arrives as an error event.
    """
    try:
        first = await anext(events)
    except ValueError as exc:
        await events.aclose()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except BaseException:
        await events.aclose()
        raise

    async def body() -> AsyncIterator[str]:
        try:
            event, data = first
            yield sse(event, data)
            async for event, data in events:
                yield sse(event, data)
        except Exception as exc:  # noqa: BLE001 - the status line has already been sent
            log.warning("streamed chat failed after it started (%s)", exc)
            yield sse("error", {"detail": f"{type(exc).__name__}: {exc}"})
        finally:
            # Also runs when the client goes away mid-stream: stops the model call and stores nothing.
            await events.aclose()

    return StreamingResponse(body(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


bearer = HTTPBearer(auto_error=False, description="The value of CACHE_API_KEY")


async def require_api_key(
    request: Request, creds: HTTPAuthorizationCredentials | None = Depends(bearer)
) -> None:
    """Let the request through only with the right key, when one is configured."""
    expected: str = request.app.state.api_key
    if not expected:
        return
    given = creds.credentials if creds else ""
    # compare_digest takes the same time wherever the strings differ, so timing gives nothing away.
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="missing or wrong API key",
                            headers={"WWW-Authenticate": "Bearer"})


async def enforce_rate_limit(request: Request) -> None:
    """Refuse a chat request with 429 once its client has sent more than the limit this minute.

    The client is the request's IP address, hashed so Redis never holds it. Behind a reverse proxy,
    run uvicorn with --proxy-headers and --forwarded-allow-ips so that address is the real client's.
    If Redis can't count, the request goes through: a Redis blip must not turn everyone away.
    """
    limit: int = request.app.state.rate_limit
    if not limit:
        return
    store = request.app.state.cache.store
    address = request.client.host if request.client else "unknown"
    try:
        count, retry_after = await store.count_request(hashlib.sha256(address.encode()).hexdigest()[:16])
    except Exception as exc:  # noqa: BLE001
        log.warning("rate limit check failed (%s); letting the request through", exc)
        return
    if count <= limit:
        return
    with suppress(Exception):
        await store.record_rate_limited()
    raise HTTPException(status_code=429, headers={"Retry-After": str(retry_after)},
                        detail=f"over the limit of {limit} chat requests per minute; retry in {retry_after} s")


def create_app(
    cache: SemanticCache | None = None, prune_interval: float | None = None, api_key: str | None = None,
    rate_limit: int | None = None,
) -> FastAPI:
    """`api_key=None` reads CACHE_API_KEY from the settings; `""` turns the check off.
    `rate_limit=None` reads RATE_LIMIT_PER_MINUTE; `0` turns the limit off."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.api_key = get_settings().cache_api_key if api_key is None else api_key
        if not app.state.api_key:
            log.warning("CACHE_API_KEY is not set: anyone who can reach this server can use and clear the cache")
        app.state.rate_limit = get_settings().rate_limit_per_minute if rate_limit is None else rate_limit
        if app.state.rate_limit:
            log.info("chat limited to %d requests per minute per client", app.state.rate_limit)
        app.state.cache = cache or build_cache(get_settings())
        loaded = await app.state.cache.rebuild_index()
        log.info("semantic cache ready: %d entries loaded from Redis", loaded)
        interval = get_settings().prune_interval_seconds if prune_interval is None else prune_interval
        pruner = asyncio.create_task(prune_periodically(app.state.cache, interval)) if interval > 0 else None
        try:
            yield
        finally:
            if pruner is not None:
                pruner.cancel()
                with suppress(asyncio.CancelledError):
                    await pruner
            await app.state.cache.store.redis.aclose()

    app = FastAPI(title="LLMOps Semantic Cache", version="0.1.0", lifespan=lifespan)

    def get_cache(request: Request) -> SemanticCache:
        return request.app.state.cache

    protected = [Depends(require_api_key)]

    # The key check runs first, so requests without the key are refused before they are counted.
    @app.post("/v1/chat", dependencies=[*protected, Depends(enforce_rate_limit)])
    async def chat(body: ChatRequest, request: Request) -> CacheResult:
        cache = get_cache(request)
        args = dict(system=body.system, threshold=body.threshold, bypass_cache=body.bypass_cache)
        if body.stream:
            return await _stream_chat(cache.complete_stream(body.as_messages(), **args))
        try:
            return await cache.complete(body.as_messages(), **args)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/metrics", dependencies=protected)  # its events include recent prompts
    async def metrics(request: Request, events: int = 100) -> dict:
        cache = get_cache(request)
        return {"summary": await cache.summary(), "events": await cache.store.events(min(events, 500))}

    @app.get("/metrics", dependencies=protected, response_class=Response)
    async def prometheus_metrics(request: Request) -> Response:
        """The same counters in the Prometheus text format, for a scraper."""
        return Response(await prometheus.render(get_cache(request)), media_type=prometheus.CONTENT_TYPE)

    @app.delete("/api/cache", dependencies=protected)
    async def clear_cache(request: Request, reset_metrics: bool = False) -> dict:
        cache = get_cache(request)
        deleted = await cache.clear()
        if reset_metrics:
            await cache.store.reset_metrics()
        return {"deleted_entries": deleted, "metrics_reset": reset_metrics}

    @app.get("/healthz")  # open on purpose, for container health checks; it shows only counts
    async def healthz(request: Request) -> dict:
        cache = get_cache(request)
        stored, _ = await cache.store.count_entries()  # also proves Redis answers
        return {"status": "ok", "cache_entries": stored, "indexed_entries": cache.index.size,
                "namespaces": cache.index.namespaces}

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(STATIC / "dashboard.html")

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/dashboard")

    return app


logging.basicConfig(level=logging.INFO)
app = create_app()
