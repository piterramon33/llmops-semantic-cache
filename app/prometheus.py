"""The cache's counters in the Prometheus text format, for GET /metrics.

Written by hand (the format is plain text), so the app needs no extra dependency. The counters
live in Redis, so every replica reports the same totals: scrape one of them, or aggregate with max().
DELETE /api/cache?reset_metrics=true sets them back to zero, which Prometheus treats as a counter reset.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cache import SemanticCache

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
PREFIX = "semcache_"

# (metric name without prefix and _total, field in the Redis metrics hash, help text)
COUNTERS = (
    ("requests", "requests", "Requests answered."),
    ("lookups", "lookups", "Requests that looked in the cache. The hit rate is hits / lookups."),
    ("hits", "hits", "Requests answered from the cache."),
    ("misses", "misses", "Requests the model answered, bypassed ones included."),
    ("bypassed", "bypassed", "Requests sent with bypass_cache."),
    ("not_stored", "not_stored", "Model answers not stored, such as refusals and truncated answers."),
    ("degraded", "degraded", "Requests answered without the cache because embeddings or Redis failed."),
    ("verifier_rejections", "rejected", "Similar cached answers the verifier rejected, so the model answered."),
    ("coalesced", "coalesced", "Requests that shared the answer of an identical request in flight."),
    ("rate_limited", "rate_limited", "Chat requests refused with 429 because a client went over RATE_LIMIT_PER_MINUTE."),
    ("saved_usd", "saved_usd", "Model cost avoided by cache hits, in US dollars."),
    ("llm_spend_usd", "llm_spend_usd", "Spent on the model, in US dollars."),
    ("embedding_spend_usd", "embedding_spend_usd", "Spent on embeddings, in US dollars."),
    ("verify_spend_usd", "verify_spend_usd", "Spent on checking hits with the verifier, in US dollars."),
    ("tokens_saved", "tokens_saved", "Model tokens avoided by cache hits."),
)


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


async def render(cache: SemanticCache) -> str:
    m = await cache.store.metrics()
    stored, exact_only = await cache.store.count_entries()
    lines: list[str] = []

    def metric(name: str, kind: str, help_text: str, samples: list[tuple[str, float]]) -> None:
        lines.append(f"# HELP {PREFIX}{name} {help_text}")
        lines.append(f"# TYPE {PREFIX}{name} {kind}")
        lines.extend(f"{PREFIX}{sample} {_number(value)}" for sample, value in samples)

    for name, field, help_text in COUNTERS:
        metric(name, "counter", help_text, [(f"{name}_total", m[field])])

    # Hits that shared an in-flight answer record no latency, so they are left out of the hit count.
    served = max(m["hits"] - m["coalesced"], 0)
    metric("hit_latency_seconds", "summary", "Time to answer a cache hit.",
           [("hit_latency_seconds_sum", m["hit_latency_ms_total"] / 1000), ("hit_latency_seconds_count", served)])
    metric("miss_latency_seconds", "summary", "Time to answer a miss, model call included.",
           [("miss_latency_seconds_sum", m["miss_latency_ms_total"] / 1000),
            ("miss_latency_seconds_count", m["misses"])])

    metric("cache_entries", "gauge", "Answers stored in Redis.", [("cache_entries", stored)])
    metric("exact_only_entries", "gauge", "Stored answers with no embedding, served to exact repeats only.",
           [("exact_only_entries", exact_only)])
    metric("indexed_entries", "gauge", "Vectors in this process's FAISS index.",
           [("indexed_entries", cache.index.size)])
    metric("similarity_threshold", "gauge", "Default similarity a cached answer needs to be served.",
           [("similarity_threshold", cache.threshold)])
    metric("info", "gauge", "The model that answers misses.", [(f'info{{model="{_label(cache.llm.model)}"}}', 1)])
    return "\n".join(lines) + "\n"
