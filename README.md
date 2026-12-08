# LLMOps Semantic Cache

A caching layer that sits in front of the Claude API and answers **semantically similar** prompts from cache instead of paying for a new model call. A dashboard tracks hit rate and dollars saved.

**Stack:** Python · FastAPI · Redis · OpenAI embeddings · FAISS · Claude API

![Dashboard: hit rate, dollars saved and per-request latency updating as requests arrive](docs/dashboard.gif)

<sub>Recorded with simulated traffic: offline embedder, a stub model with realistic latency and token counts, priced at Claude Opus 5.5 rates. Re-record it with `python scripts/record_dashboard_gif.py`.</sub>

```
            ┌────────────────────────────── POST /v1/chat ───────────────────────────────┐
            │                                                                            │
 prompt ──► 01 embed (OpenAI) ──► 02 FAISS search ──► 03 similarity ≥ threshold? ──yes──► cached answer
                                   (per namespace)            │
                                                              no
                                                              ▼
                                  04 call Claude ──► store embedding + answer (Redis + FAISS) ──► answer
                                                              │
                                  05 metrics (Redis) ──► /dashboard: hit rate, $ saved, latency
```

## How it works

| Step | Where | What happens |
|---|---|---|
| 01 Embed | `app/embeddings.py` | Every prompt is embedded with `text-embedding-3-small` and L2-normalised, so inner product = cosine similarity. |
| 02 Search | `app/vector_index.py` | Exact inner-product search (`IndexIDMap(IndexFlatIP)`) over earlier prompts in the same **namespace**. |
| 03 Serve hit | `app/cache.py` | If the best neighbour scores at or above `SIMILARITY_THRESHOLD` (default `0.92`), its stored answer is returned and the model is not called. |
| 04 Miss | `app/llm.py`, `app/store.py` | Claude (`claude-opus-5-5`) answers; the embedding, answer and token usage go to Redis and FAISS. |
| 05 Track | `app/store.py`, `app/static/dashboard.html` | Hits, misses, dollars saved, embedding overhead and latency are counted in Redis and shown at `/dashboard`. |

### Correctness rules

- **Scoped matches.** A namespace is a hash of model + system prompt + all earlier turns. A prompt can only match prompts asked in exactly the same context. Similar wording under a different system prompt or a different conversation never hits.
- **Only good answers are cached.** Responses are stored only when `stop_reason == "end_turn"`. Refusals and truncated (`max_tokens`) answers are not.
- **Redis is the source of truth.** Entries carry their embedding bytes and a TTL (`CACHE_TTL_SECONDS`, default 7 days). FAISS is rebuilt from Redis on startup. A FAISS match whose Redis entry has expired counts as a miss and is removed from the index.
- **Never less available than the model alone.** If the embedding call fails (outage, rate limit, no credits) or Redis is unreachable, the request goes straight to Claude. The response carries a `cache_error` explaining why, and the dashboard counts it as "answered without the cache". Errors from Claude itself still reach the caller unchanged.
- **Honest savings.** On a miss the entry stores its real token usage and cost. A hit is credited with that cost as *saved*. The dashboard also shows *net* savings after subtracting what every embedding call cost.

## Quick start

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY and OPENAI_API_KEY
docker compose up --build
```

Open http://localhost:8000/dashboard, then send prompts:

```bash
curl -s localhost:8000/v1/chat -H 'content-type: application/json' \
  -d '{"prompt": "What are the main benefits of semantic caching for LLM apps?"}'

# a paraphrase - should come back with "cached": true
curl -s localhost:8000/v1/chat -H 'content-type: application/json' \
  -d '{"prompt": "What are the key benefits of semantic caching in LLM applications?"}'
```

### Run locally without Docker

```bash
python -m venv .venv && . .venv/bin/activate     # Python 3.11-3.14 (faiss-cpu has no 3.15 wheel yet)
pip install -r requirements-dev.txt
docker run -d -p 6379:6379 redis:7-alpine
uvicorn app.main:app --reload
```

No OpenAI key? Set `EMBEDDER=hashing` to use an offline bag-of-words embedder. It matches near-identical wording only, so treat it as a demo, not semantics.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat` | `{"prompt": "..."}` or `{"messages": [...]}`, plus optional `system`, `threshold` (per-request override) and `bypass_cache` |
| `GET` | `/api/metrics` | Summary (hit rate, saved / net saved USD, spend, latency) and recent request events |
| `DELETE` | `/api/cache?reset_metrics=true` | Drop all cached entries (and optionally the counters) |
| `GET` | `/dashboard` | Live dashboard, refreshes every 5 s |
| `GET` | `/healthz` | Redis ping and index size |

Example response:

```json
{
  "response": "Semantic caching reduces cost and latency by ...",
  "cached": true,
  "similarity": 0.957,
  "matched_prompt": "What are the main benefits of semantic caching for LLM apps?",
  "model": "claude-opus-5-5",
  "cost_usd": 0.0000002,
  "saved_usd": 0.0142,
  "latency_ms": 212.4
}
```

## Configuration

All settings come from environment variables (see `.env.example`):

| Variable | Default | Notes |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.92` | Higher means fewer but safer hits. Tune it on your own traffic: log a sample of hits and check the answers really fit. |
| `CACHE_TTL_SECONDS` | `604800` | `0` disables expiry. Keep it short for time-sensitive answers. |
| `CLAUDE_MODEL` / `CLAUDE_EFFORT` | `claude-opus-5-5` / `medium` | Effort is `low`…`max`. |
| `LLM_INPUT_PRICE_PER_MTOK` / `LLM_OUTPUT_PRICE_PER_MTOK` | `4.00` / `20.00` | Used to price misses and savings. Update them if you change model or prices change. |
| `EMBEDDING_MODEL` / `EMBEDDING_PRICE_PER_MTOK` | `text-embedding-3-small` / `0.02` | |
| `REDIS_URL` | `redis://localhost:6379/0` | |

Claude calls enable server-side **refusal fallbacks** (`fallbacks="default"`). If a safety classifier declines a request, it is retried on a fallback model inside the same call. Savings are still priced at the configured model's rates.

## Tests

```bash
pytest -q
```

The suite runs with no API keys and no Redis server: it uses fakeredis, a deterministic embedder and fake SDK clients. It covers hits and misses, namespace scoping, threshold overrides, not caching refusals or truncated answers, TTL expiry, rebuilding the index after a restart, metrics, the HTTP API, and the request shape sent to OpenAI and Anthropic.

## Limits and next steps

- **One process per cache.** The FAISS index lives in memory, so run a single uvicorn worker (as the Dockerfile does) or one cache service per replica. For a shared index, move vectors to Redis Stack / RediSearch vector search.
- **Exact search.** `IndexFlatIP` is exact and fine up to roughly a few hundred thousand entries per namespace. Beyond that, switch to `IndexHNSWFlat` or IVF.
- **Concurrent duplicate misses** of the same new prompt each call the model; single-flight de-duplication would fix that.
- **Not every prompt should be cached.** Leave personalised or time-sensitive requests out with `bypass_cache: true`.

## License

MIT
