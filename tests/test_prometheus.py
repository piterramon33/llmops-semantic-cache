"""GET /metrics: the counters in the Prometheus text format, read back with the official parser."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app import prometheus
from app.main import create_app
from app.store import AMOUNTS, COUNTERS

from .conftest import make_cache


def samples(text: str) -> dict[str, float]:
    """Sample name (with its labels, if any) -> value. Fails if the text isn't valid exposition format."""
    out = {}
    for family in text_string_to_metric_families(text):
        for s in family.samples:
            labels = ",".join(f'{k}="{v}"' for k, v in sorted(s.labels.items()))
            out[f"{s.name}{{{labels}}}" if labels else s.name] = s.value
    return out


def types(text: str) -> dict[str, str]:
    return {f.name: f.type for f in text_string_to_metric_families(text)}


@pytest.fixture
def client(redis, llm):
    with TestClient(create_app(make_cache(redis, llm), api_key="")) as c:
        yield c


def test_counts_a_miss_and_a_hit(client):
    client.post("/v1/chat", json={"prompt": "Tell me the capital of France"})
    client.post("/v1/chat", json={"prompt": "tell me the capital of France please"})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
    s = samples(r.text)
    assert s["semcache_requests_total"] == 2
    assert s["semcache_lookups_total"] == 2
    assert s["semcache_hits_total"] == 1 and s["semcache_misses_total"] == 1
    assert s["semcache_cache_entries"] == 1 and s["semcache_indexed_entries"] == 1
    assert s["semcache_saved_usd_total"] > 0 and s["semcache_llm_spend_usd_total"] > 0
    assert s["semcache_hit_latency_seconds_count"] == 1 and s["semcache_miss_latency_seconds_count"] == 1
    assert s["semcache_hit_latency_seconds_sum"] >= 0
    assert s["semcache_similarity_threshold"] == 0.8
    assert s['semcache_info{model="claude-opus-5-5"}'] == 1


def test_metric_types(client):
    t = types(client.get("/metrics").text)
    assert t["semcache_requests"] == "counter" and t["semcache_saved_usd"] == "counter"
    assert t["semcache_hit_latency_seconds"] == "summary"
    assert t["semcache_cache_entries"] == "gauge"


def test_every_stored_counter_is_exported():
    exported = {field for _, field, _ in prometheus.COUNTERS}
    latency = {"hit_latency_ms_total", "miss_latency_ms_total"}  # exported as the two summaries
    assert exported | latency == set(COUNTERS) | set(AMOUNTS)


def test_reset_sets_the_counters_back_to_zero(client):
    client.post("/v1/chat", json={"prompt": "Tell me the capital of France"})
    client.delete("/api/cache?reset_metrics=true")
    s = samples(client.get("/metrics").text)
    assert s["semcache_requests_total"] == 0 and s["semcache_cache_entries"] == 0


def test_needs_the_key_when_one_is_set(redis, llm):
    with TestClient(create_app(make_cache(redis, llm), api_key="k")) as c:
        assert c.get("/metrics").status_code == 401
        assert c.get("/metrics", headers={"Authorization": "Bearer k"}).status_code == 200


class FakeStore:
    def __init__(self, metrics):
        self._metrics = metrics

    async def metrics(self):
        return {name: self._metrics.get(name, 0.0) for name in (*COUNTERS, *AMOUNTS)}

    async def count_entries(self):
        return 7, 2


def fake_cache(metrics, model="claude-opus-5-5"):
    return SimpleNamespace(store=FakeStore(metrics), index=SimpleNamespace(size=5), threshold=0.92,
                           llm=SimpleNamespace(model=model))


async def test_shared_hits_are_left_out_of_the_hit_latency_count():
    text = await prometheus.render(fake_cache({"hits": 10, "coalesced": 4, "hit_latency_ms_total": 1500.0}))
    s = samples(text)
    assert s["semcache_hit_latency_seconds_count"] == 6
    assert s["semcache_hit_latency_seconds_sum"] == pytest.approx(1.5)
    assert s["semcache_exact_only_entries"] == 2 and s["semcache_cache_entries"] == 7


async def test_small_dollar_amounts_and_odd_model_names_survive():
    text = await prometheus.render(fake_cache({"saved_usd": 0.00005}, model='we"ird\\model\nname'))
    s = samples(text)
    assert s["semcache_saved_usd_total"] == pytest.approx(0.00005)
    assert s['semcache_info{model="we"ird\\model\nname"}'] == 1
    assert "\nsemcache_requests_total 0\n" in text  # whole numbers are written without ".0"
