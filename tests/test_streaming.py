"""stream: true - the answer arrives as it is written, and the cache still stores only finished answers."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.llm import ClaudeClient, LLMResult
from app.main import create_app

from .conftest import EXPECTED_MISS_COST, FakeLLM, make_cache

Q = [{"role": "user", "content": "Tell me the capital of France"}]
PARAPHRASE = [{"role": "user", "content": "tell me the capital of France please"}]


class StreamingLLM(FakeLLM):
    """A FakeLLM that can also stream its answer in small pieces.

    gate: when set, the stream waits on it after the first piece, so a test can act mid-stream.
    error: raised after the first piece, like a connection dropping halfway.
    cacheable: what the final LLMResult says, e.g. False for a refusal a fallback model finished.
    """

    def __init__(self, chunk: int = 6) -> None:
        super().__init__()
        self.chunk = chunk
        self.gate: asyncio.Event | None = None
        self.error: Exception | None = None
        self.cacheable = True
        self.stream_closed_early = False
        self.streams = 0

    async def stream(self, system, messages):
        self.calls.append((system, messages))
        self.streams += 1
        text = self.text if self.text is not None else f"answer #{len(self.calls)} to: {messages[-1]['content']}"
        pieces = [text[i:i + self.chunk] for i in range(0, len(text), self.chunk)]
        finished = False
        try:
            for n, piece in enumerate(pieces):
                yield piece
                if n == 0 and self.gate is not None:
                    await self.gate.wait()
                if n == 0 and self.error is not None:
                    raise self.error
            yield LLMResult(text=text, model=self.model, stop_reason=self.stop_reason,
                            input_tokens=1_000, output_tokens=500, cacheable=self.cacheable)
            finished = True
        finally:
            self.stream_closed_early = not finished


async def collect(events):
    return [event async for event in events]


def deltas(events) -> list[str]:
    return [data for name, data in events if name == "delta"]


# --- the cache ---------------------------------------------------------------------------------


async def test_a_miss_streams_in_pieces_then_is_stored(redis):
    llm = StreamingLLM()
    cache = make_cache(redis, llm)
    events = await collect(cache.complete_stream(Q))

    assert events[0] == ("start", {"cached": False})
    assert len(deltas(events)) > 1
    name, result = events[-1]
    assert name == "done" and not result.cached and result.entry_id is not None
    assert "".join(deltas(events)) == result.response
    assert result.cost_usd == pytest.approx(EXPECTED_MISS_COST)

    again = await cache.complete(PARAPHRASE)  # the streamed answer is in the cache like any other
    assert again.cached and again.response == result.response and len(llm.calls) == 1


async def test_a_hit_arrives_whole_in_one_delta(redis):
    llm = StreamingLLM()
    cache = make_cache(redis, llm)
    first = await cache.complete(Q)
    events = await collect(cache.complete_stream(PARAPHRASE))

    assert events[0] == ("start", {"cached": True})
    assert deltas(events) == [first.response]
    assert events[-1][1].cached and llm.streams == 0


async def test_a_client_that_cannot_stream_still_answers_in_one_piece(cache, llm):
    assert not hasattr(llm, "stream")
    events = await collect(cache.complete_stream(Q))
    assert events[0] == ("start", {"cached": False})
    assert deltas(events) == [events[-1][1].response] and len(llm.calls) == 1


async def test_closing_the_stream_midway_stops_the_model_and_stores_nothing(redis):
    llm = StreamingLLM()
    llm.gate = asyncio.Event()  # never opened: the model is "still writing"
    cache = make_cache(redis, llm)
    events = cache.complete_stream(Q)
    assert await anext(events) == ("start", {"cached": False})
    assert (await anext(events))[0] == "delta"
    await events.aclose()  # the client went away

    assert llm.stream_closed_early
    summary = await cache.summary()
    assert summary["cache_entries"] == 0 and summary["exact_only_entries"] == 0
    assert cache.index.size == 0 and cache._inflight == {}
    llm.gate.set()
    assert not (await cache.complete(Q)).cached  # the next request asks the model again


async def test_an_error_mid_stream_raises_and_stores_nothing(redis):
    llm = StreamingLLM()
    llm.error = ConnectionError("stream dropped")
    cache = make_cache(redis, llm)
    events = cache.complete_stream(Q)
    seen = [await anext(events), await anext(events)]
    assert seen[0][0] == "start" and seen[1][0] == "delta"
    with pytest.raises(ConnectionError):
        await anext(events)
    assert (await cache.summary())["cache_entries"] == 0 and cache._inflight == {}


async def test_an_answer_a_fallback_finished_is_sent_but_not_stored(redis):
    llm = StreamingLLM()
    llm.cacheable = False
    cache = make_cache(redis, llm)
    result = (await collect(cache.complete_stream(Q)))[-1][1]
    assert result.response and result.stop_reason == "end_turn" and result.entry_id is None
    assert (await cache.summary())["not_stored"] == 1
    assert not (await cache.complete(Q)).cached


async def test_a_waiting_request_does_not_get_an_answer_the_leader_would_not_store(redis):
    llm = StreamingLLM()
    llm.cacheable, llm.gate = False, asyncio.Event()
    cache = make_cache(redis, llm)
    leader = cache.complete_stream(Q)
    await anext(leader)
    follower = asyncio.create_task(cache.complete(Q))
    await asyncio.sleep(0.05)
    llm.gate.set()
    await collect(leader)
    result = await follower
    assert not result.coalesced and len(llm.calls) == 2  # the follower asked the model itself


async def test_a_streaming_leader_that_disconnects_does_not_strand_its_followers(redis):
    llm = StreamingLLM()
    llm.gate = asyncio.Event()
    cache = make_cache(redis, llm)
    leader = cache.complete_stream(Q)
    await anext(leader)
    follower = asyncio.create_task(cache.complete(Q))  # waits on the leader
    await asyncio.sleep(0.05)
    await leader.aclose()

    result = await asyncio.wait_for(follower, timeout=5)
    assert not result.coalesced and result.entry_id is not None and len(llm.calls) == 2
    assert cache._inflight == {}


async def test_a_streaming_follower_gets_the_leaders_answer_in_one_delta(redis):
    llm = StreamingLLM()
    llm.gate = asyncio.Event()
    cache = make_cache(redis, llm)
    leader = cache.complete_stream(Q)
    await anext(leader)
    follower = asyncio.create_task(collect(cache.complete_stream(Q)))
    await asyncio.sleep(0.05)
    llm.gate.set()
    leader_result = (await collect(leader))[-1][1]
    events = await follower

    assert events[0] == ("start", {"cached": True})
    assert deltas(events) == [leader_result.response]
    assert events[-1][1].coalesced and len(llm.calls) == 1


async def test_a_disconnect_after_the_answer_finished_still_stores_and_counts_it(redis):
    llm = StreamingLLM()
    cache = make_cache(redis, llm)
    saving, release = asyncio.Event(), asyncio.Event()
    save_entry = cache.store.save_entry

    async def slow_save(entry):
        saving.set()
        await release.wait()
        await save_entry(entry)

    cache.store.save_entry = slow_save
    task = asyncio.create_task(cache.complete(Q, on_text=lambda text: None))
    await saving.wait()  # the model is done; the answer is being stored
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    for _ in range(50):
        if (await cache.summary())["misses"] == 1:
            break
        await asyncio.sleep(0.02)

    summary = await cache.summary()
    assert summary["misses"] == 1 and summary["llm_spend_usd"] == pytest.approx(EXPECTED_MISS_COST)
    assert summary["cache_entries"] == 1 and cache.index.size == 1  # Redis and FAISS, both or neither
    assert (await cache.complete(PARAPHRASE)).cached


async def test_a_stream_is_counted_like_any_request(redis):
    llm = StreamingLLM()
    cache = make_cache(redis, llm)
    await collect(cache.complete_stream(Q))
    await collect(cache.complete_stream(PARAPHRASE))
    summary = await cache.summary()
    assert (summary["requests"], summary["misses"], summary["hits"]) == (2, 1, 1)


# --- the HTTP API --------------------------------------------------------------------------------


def parse_sse(text: str) -> list[tuple[str, object]]:
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


@pytest.fixture
def streaming_llm():
    return StreamingLLM()


@pytest.fixture
def client(redis, streaming_llm):
    with TestClient(create_app(make_cache(redis, streaming_llm), api_key="")) as c:
        yield c


def test_stream_true_sends_server_sent_events(client):
    response = client.post("/v1/chat", json={"prompt": "Tell me the capital of France", "stream": True})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)

    assert events[0] == ("start", {"cached": False})
    texts = [data["text"] for name, data in events if name == "delta"]
    assert len(texts) > 1
    name, done = events[-1]
    assert name == "done" and done["cached"] is False and "".join(texts) == done["response"]


def test_the_done_event_matches_the_plain_response(client):
    client.post("/v1/chat", json={"prompt": "Tell me the capital of France"})
    plain = client.post("/v1/chat", json={"prompt": "tell me the capital of France please"}).json()
    streamed = parse_sse(client.post(
        "/v1/chat", json={"prompt": "tell me the capital of France please", "stream": True}).text)[-1][1]
    assert set(streamed) == set(plain)
    for key in ("response", "cached", "similarity", "matched_prompt", "model", "entry_id"):
        assert streamed[key] == plain[key]


def test_text_with_newlines_keeps_the_event_framing(client, streaming_llm):
    streaming_llm.text = "line one\n\nline two\r\nevent: fake\ndata: {}"
    events = parse_sse(client.post("/v1/chat", json={"prompt": "hi", "stream": True}).text)
    assert "".join(data["text"] for name, data in events if name == "delta") == streaming_llm.text
    assert [name for name, _ in events][-1] == "done"


def test_a_bad_streaming_request_still_gets_422(client):
    body = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
            "stream": True}
    assert client.post("/v1/chat", json=body).status_code == 422


def test_an_error_before_any_text_keeps_its_status(redis):
    class Broken(StreamingLLM):
        async def stream(self, system, messages):
            raise RuntimeError("model unavailable")
            yield  # pragma: no cover - makes this an async generator

    with TestClient(create_app(make_cache(redis, Broken()), api_key=""), raise_server_exceptions=False) as c:
        assert c.post("/v1/chat", json={"prompt": "hi", "stream": True}).status_code == 500


def test_an_error_after_text_arrives_as_an_error_event(client, streaming_llm):
    streaming_llm.error = ConnectionError("stream dropped")
    response = client.post("/v1/chat", json={"prompt": "hi", "stream": True})
    events = parse_sse(response.text)
    assert response.status_code == 200
    assert [name for name, _ in events] == ["start", "delta", "error"]
    assert "ConnectionError" in events[-1][1]["detail"]
    assert client.get("/api/metrics").json()["summary"]["cache_entries"] == 0


def test_streaming_needs_the_key_when_one_is_set(redis, streaming_llm):
    with TestClient(create_app(make_cache(redis, streaming_llm), api_key="k3y")) as c:
        body = {"prompt": "hi", "stream": True}
        assert c.post("/v1/chat", json=body).status_code == 401
        assert streaming_llm.calls == []
        ok = c.post("/v1/chat", json=body, headers={"Authorization": "Bearer k3y"})
        assert ok.status_code == 200 and parse_sse(ok.text)[-1][0] == "done"


# --- ClaudeClient.stream against a fake SDK --------------------------------------------------------


class FakeSDKStream:
    def __init__(self, pieces, final):
        self._pieces, self._final = pieces, final

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    @property
    def text_stream(self):  # like the SDK: a property holding an async iterator of text deltas
        async def gen():
            for piece in self._pieces:
                yield piece
        return gen()

    async def get_final_message(self):
        return self._final


def fake_anthropic(content, pieces):
    final = SimpleNamespace(content=content, model="claude-opus-5-5", stop_reason="end_turn",
                            usage=SimpleNamespace(input_tokens=10, output_tokens=5))
    calls = []

    def stream(**kwargs):
        calls.append(kwargs)
        return FakeSDKStream(pieces, final)

    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream))), calls


def text(t):
    return SimpleNamespace(type="text", text=t)


FALLBACK = SimpleNamespace(type="fallback")


async def run_client_stream(content, pieces):
    sdk, calls = fake_anthropic(content, pieces)
    client = ClaudeClient("claude-opus-5-5", "medium", 1024, client=sdk)
    items = [item async for item in client.stream("Be brief.", Q)]
    return items, calls


async def test_claude_client_streams_text_then_the_result():
    items, calls = await run_client_stream([text("Paris is "), text("the capital.")], ["Paris is ", "the capital."])
    assert items[:-1] == ["Paris is ", "the capital."]
    result = items[-1]
    assert isinstance(result, LLMResult) and result.text == "Paris is the capital." and result.cacheable
    assert (result.input_tokens, result.output_tokens) == (10, 5)
    kwargs = calls[0]
    assert kwargs["fallbacks"] == "default" and kwargs["betas"] == ["server-side-fallback-2026-07-01"]
    assert kwargs["system"] == "Be brief." and kwargs["output_config"] == {"effort": "medium"}


async def test_a_fallback_before_any_text_is_still_cacheable():
    items, _ = await run_client_stream([FALLBACK, text("Paris.")], ["Paris."])
    assert items[-1].cacheable


async def test_a_fallback_after_text_is_not_cacheable():
    items, _ = await run_client_stream([text("Par"), FALLBACK, text("is.")], ["Par", "is."])
    assert items[-1].text == "Paris." and not items[-1].cacheable
