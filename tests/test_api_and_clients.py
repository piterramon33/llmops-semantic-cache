"""HTTP API plus the OpenAI / Anthropic wrappers, exercised against fake SDK clients."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.embeddings import OpenAIEmbedder
from app.llm import ClaudeClient
from app.main import create_app

from .conftest import make_cache


@pytest.fixture
def client(redis, llm):
    with TestClient(create_app(make_cache(redis, llm), api_key="")) as c:  # open, whatever .env says
        yield c


def test_chat_endpoint_hit_and_miss(client, llm):
    miss = client.post("/v1/chat", json={"prompt": "Tell me the capital of France"}).json()
    hit = client.post("/v1/chat", json={"prompt": "tell me the capital of France please"}).json()
    assert miss["cached"] is False and hit["cached"] is True
    assert hit["response"] == miss["response"] and len(llm.calls) == 1

    metrics = client.get("/api/metrics").json()
    assert metrics["summary"]["hits"] == 1 and metrics["summary"]["misses"] == 1
    assert len(metrics["events"]) == 2


def test_chat_accepts_messages_and_system(client, llm):
    body = {"system": "Be brief.", "messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "what is FAISS"}]}
    assert client.post("/v1/chat", json=body).status_code == 200
    assert llm.calls[0][0] == "Be brief." and len(llm.calls[0][1]) == 3


@pytest.mark.parametrize("body", [
    {},
    {"prompt": "a", "messages": [{"role": "user", "content": "b"}]},
    {"messages": [{"role": "assistant", "content": "b"}]},
    {"prompt": "a", "threshold": 1.5},
])
def test_chat_validation(client, body):
    assert client.post("/v1/chat", json=body).status_code == 422


def test_clear_cache_and_reset_metrics(client, llm):
    client.post("/v1/chat", json={"prompt": "Tell me the capital of France"})
    cleared = client.delete("/api/cache", params={"reset_metrics": True}).json()
    assert cleared == {"deleted_entries": 1, "metrics_reset": True}
    assert client.get("/api/metrics").json()["summary"]["requests"] == 0
    assert client.post("/v1/chat", json={"prompt": "Tell me the capital of France"}).json()["cached"] is False


def test_dashboard_and_health(client):
    page = client.get("/dashboard")
    assert page.status_code == 200 and "Semantic cache" in page.text
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/", follow_redirects=False).status_code in (302, 307)


# --- SDK wrappers ---------------------------------------------------------------

class FakeEmbeddingsAPI:
    def __init__(self):
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0, 4.0])], usage=SimpleNamespace(total_tokens=7))


@pytest.mark.asyncio
async def test_openai_embedder_normalizes_and_counts_tokens():
    api = FakeEmbeddingsAPI()
    embedder = OpenAIEmbedder("text-embedding-3-small", 2, 0.02, client=SimpleNamespace(embeddings=api))
    result = await embedder.embed("hello")
    assert api.kwargs == {"model": "text-embedding-3-small", "input": "hello", "dimensions": 2}
    assert np.allclose(result.vector, [0.6, 0.8]) and result.tokens == 7


class FakeMessagesAPI:
    def __init__(self):
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            model="claude-opus-5-5",
            stop_reason="end_turn",
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="Paris.")],
            usage=SimpleNamespace(input_tokens=12, output_tokens=3),
        )


@pytest.mark.asyncio
async def test_claude_client_request_shape_and_text_extraction():
    api = FakeMessagesAPI()
    fake = SimpleNamespace(beta=SimpleNamespace(messages=api))
    claude = ClaudeClient("claude-opus-5-5", "medium", 16000, client=fake)
    result = await claude.complete("Be brief.", [{"role": "user", "content": "Capital of France?"}])
    assert result.text == "Paris." and (result.input_tokens, result.output_tokens) == (12, 3)
    kw = api.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "Be brief."
    assert kw["output_config"] == {"effort": "medium"}
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in kw and "thinking" not in kw


FAKES_ONLY = """
import sys
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from app.embeddings import OpenAIEmbedder
from app.llm import ClaudeClient
from app.verifier import ClaudeVerifier
fake = SimpleNamespace()
OpenAIEmbedder("text-embedding-3-small", 2, 0.02, client=fake)
ClaudeClient("claude-opus-5-5", "medium", 16000, client=fake)
ClaudeVerifier("claude-haiku-5-5", "low", client=fake)
print(sorted(m for m in ("anthropic", "openai") if m in sys.modules))
"""


def test_fake_clients_never_import_the_sdks():
    # The SDK imports are slow (minutes on a cold Windows disk), and tests always pass fakes.
    # A fresh interpreter, so other tests importing anything can't hide a regression.
    out = subprocess.run([sys.executable, "-c", FAKES_ONLY], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.stdout.strip() == "[]"
