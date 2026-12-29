"""CACHE_API_KEY: with a key set, chat, metrics and clearing the cache need it; health and the page don't."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app

from .conftest import make_cache

KEY = "s3cret-key"
GOOD = {"Authorization": f"Bearer {KEY}"}


@pytest.fixture
def client(redis, llm):
    with TestClient(create_app(make_cache(redis, llm), api_key=KEY)) as c:
        yield c


@pytest.mark.parametrize("headers", [
    {},                                         # no key
    {"Authorization": "Bearer wrong"},          # wrong key
    {"Authorization": f"Bearer {KEY}x"},        # right key plus one character
    {"Authorization": f"Basic {KEY}"},          # right value, wrong scheme
    {"Authorization": "Bearer café".encode()},  # not ASCII: must be a 401, not a crash
])
def test_chat_without_the_right_key_is_refused_before_claude_is_called(client, llm, headers):
    r = client.post("/v1/chat", json={"prompt": "What is the capital of France?"}, headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert llm.calls == []


def test_the_right_key_gets_answers_and_metrics(client, llm):
    r = client.post("/v1/chat", json={"prompt": "What is the capital of France?"}, headers=GOOD)
    assert r.status_code == 200 and r.json()["cached"] is False
    assert len(llm.calls) == 1
    m = client.get("/api/metrics", headers=GOOD)
    assert m.status_code == 200 and m.json()["summary"]["requests"] == 1


def test_metrics_need_the_key_because_they_show_prompts(client):
    client.post("/v1/chat", json={"prompt": "my private question"}, headers=GOOD)
    r = client.get("/api/metrics")
    assert r.status_code == 401
    assert "my private question" not in r.text


def test_clearing_the_cache_needs_the_key(client):
    client.post("/v1/chat", json={"prompt": "What is the capital of France?"}, headers=GOOD)
    assert client.delete("/api/cache").status_code == 401
    assert client.get("/healthz").json()["cache_entries"] == 1  # nothing was deleted
    r = client.delete("/api/cache", headers=GOOD)
    assert r.status_code == 200 and r.json()["deleted_entries"] == 1


def test_health_and_dashboard_page_stay_open(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/dashboard").status_code == 200


def test_no_key_leaves_the_api_open(redis, llm):
    with TestClient(create_app(make_cache(redis, llm), api_key="")) as c:
        assert c.post("/v1/chat", json={"prompt": "hi there"}).status_code == 200
        assert c.get("/api/metrics").status_code == 200


def test_key_is_read_from_the_environment(redis, llm, monkeypatch):
    monkeypatch.setenv("CACHE_API_KEY", "from-env")
    get_settings.cache_clear()
    try:
        with TestClient(create_app(make_cache(redis, llm))) as c:
            assert c.get("/api/metrics").status_code == 401
            assert c.get("/api/metrics", headers={"Authorization": "Bearer from-env"}).status_code == 200
    finally:
        get_settings.cache_clear()


def test_dashboard_sends_the_key_and_asks_for_it():
    from app.main import STATIC

    page = (STATIC / "dashboard.html").read_text(encoding="utf-8")
    assert 'Authorization: "Bearer " + key' in page
    assert 'id="keyform"' in page and "res.status === 401" in page
