# LLMOps Semantic Cache

A caching layer that sits in front of the Claude API and answers **semantically similar** prompts from cache instead of paying for a new model call. A dashboard tracks hit rate and dollars saved.

**Stack:** Python · FastAPI · Redis · OpenAI embeddings · FAISS · Claude API

![Dashboard: hit rate, dollars saved and per-request latency updating as requests arrive](docs/dashboard.gif)

<sub>Recorded with simulated traffic: offline embedder, a stub model with realistic latency and token counts, priced at Claude Opus 5.5 rates. Re-record it with `python scripts/record_dashboard_gif.py`.</sub>

```
            ┌────────────────────────────── POST /v1/chat ───────────────────────────────┐
            │                                                                            │
 prompt ──► 0 same prompt in flight? ──yes──► wait, share its answer
              │ no
              ▼
            00 exact repeat? ──yes──► cached answer
              │ no
              ▼
            01 embed (OpenAI) ──► 02 FAISS search ──► 03 similarity ≥ threshold? ──yes──► 03b Haiku: same question? ──yes──► cached answer
                                   (per namespace)            │                                       │
                                                              no ◄────────────────────────────────── no
                                                              ▼
                                  04 call Claude ──► store embedding + answer (Redis + FAISS) ──► answer
                                                              │
                                  05 metrics (Redis) ──► /dashboard: hit rate, $ saved, latency
```

## How it works

| Step | Where | What happens |
|---|---|---|
| 0 In flight | `app/cache.py` | If an identical request (same prompt text in the same namespace) is still being answered, this one waits for that answer instead of starting its own. Five copies of a new prompt arriving together cost one model call. If the first request fails or gets an answer that can't be cached, the others go on by themselves. |
| 00 Exact repeat | `app/store.py` | The same prompt text (surrounding whitespace ignored) in the same namespace is looked up by hash in Redis and served at once: no embedding, no check. Repeats keep working even when OpenAI is down. |
| 01 Embed | `app/embeddings.py` | Every prompt is embedded with `text-embedding-3-small` and L2-normalised, so inner product = cosine similarity. |
| 02 Search | `app/vector_index.py` | Exact inner-product search (`IndexIDMap(IndexFlatIP)`) over earlier prompts in the same **namespace**. |
| 03 Candidate hit | `app/cache.py` | If the best neighbour scores at or above `SIMILARITY_THRESHOLD` (default `0.92`), it becomes a candidate. |
| 03b Verify hit | `app/verifier.py` | Claude Haiku 5.5 reads the new prompt, the cached prompt and the cached answer and returns a strict yes/no (structured output). Yes: the cached answer is served and the big model is not called. No: it's a miss. Exact repeats skip the check. |
| 04 Miss | `app/llm.py`, `app/store.py` | Claude (`claude-opus-5-5`) answers; the embedding, answer and token usage go to Redis and FAISS. If the embedding call failed, the answer still goes to Redis without an embedding, so exact repeats of it are served during the outage. |
| 05 Track | `app/store.py`, `app/static/dashboard.html` | Hits, misses, dollars saved, embedding overhead and latency are counted in Redis and shown at `/dashboard`. |

### Correctness rules

- **Scoped matches.** A namespace is a hash of model + system prompt + all earlier turns. A prompt can only match prompts asked in exactly the same context. Similar wording under a different system prompt or a different conversation never hits.
- **Similar is not the same.** Embeddings capture what a question is about, not what it asks. In a live test with `text-embedding-3-small`, *"What are the main **drawbacks** of semantic caching…"* scored **0.931** against *"…main **benefits**…"*, higher than a genuine rewording (0.929), so no threshold separates them. That's why every non-identical hit is checked by Haiku before it is served. If the check fails (error, refusal, unparsable verdict), the candidate is not served: the model answers.
- **Only good answers are cached.** Responses are stored only when `stop_reason == "end_turn"`. Refusals and truncated (`max_tokens`) answers are not.
- **Redis is the source of truth.** Entries carry their embedding bytes and a TTL (`CACHE_TTL_SECONDS`, default 7 days). FAISS is rebuilt from Redis on startup. A FAISS match whose Redis entry has expired counts as a miss and is removed from the index. Every `PRUNE_INTERVAL_SECONDS` (default 10 minutes) the server also asks Redis which indexed entries still exist and drops the rest, so expired or evicted entries don't pile up in memory. The same sweep checks the answers kept for exact repeats only, so one Redis evicts early stops being counted in "cached entries". If Redis can't answer, nothing is removed.
- **Never less available than the model alone.** If the embedding call fails (outage, rate limit, no credits) or Redis is unreachable, the request goes straight to Claude. The response carries a `cache_error` explaining why, and the dashboard counts it as "answered without the cache". It still counts towards the hit rate if Redis could check for an exact repeat. When only the embedding call failed, the answer is still stored for exact repeats (see step 04), so asking the same thing again during the outage costs nothing. Errors from Claude itself still reach the caller unchanged.
- **Honest savings.** On a miss the entry stores its real token usage and cost. A hit is credited with that cost as *saved*. The dashboard also shows *net* savings after subtracting what every embedding call and every hit check cost.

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
| `POST` | `/v1/chat` | `{"prompt": "..."}` or `{"messages": [...]}`, plus optional `system`, `threshold` (per-request override), `bypass_cache` and `stream` |
| `GET` | `/api/metrics` | Summary (hit rate, saved / net saved USD, spend, latency) and recent request events |
| `GET` | `/metrics` | The same counters in the Prometheus text format, for Prometheus, Grafana Agent and the like |
| `DELETE` | `/api/cache?reset_metrics=true` | Drop all cached entries (and optionally the counters) |
| `GET` | `/dashboard` | Live dashboard, refreshes every 5 s |
| `GET` | `/healthz` | Redis check, stored entries and index size |

**API key.** Set `CACHE_API_KEY` before you put the service where others can reach it. Then `/v1/chat`, `/api/metrics` (its events include recent prompts), `/metrics` and `DELETE /api/cache` answer 401 unless the request sends `Authorization: Bearer <key>`. Without a key, anyone who reaches the server can spend your Claude credits, read recent prompts and clear the cache. The app logs a warning at startup when no key is set. `/healthz` and the dashboard page stay open: health checks need no key, and the dashboard asks for the key once and keeps it in the tab's session storage until the tab closes.

**Rate limit.** With `RATE_LIMIT_PER_MINUTE` set, one client (one IP address) may send that many chat requests per minute. Past it, `/v1/chat` answers 429 with a `Retry-After` header saying how many seconds to wait, and the request never reaches Claude. Streamed requests count too; metrics, `/metrics`, `/healthz` and clearing the cache are not limited, so Prometheus and health checks never hit it. A request without the right key gets its 401 before it is counted. The counts live in Redis, so the limit holds across replicas; the IP address is hashed before it goes into Redis. The minute is a fixed window, so a client can send up to twice the limit across the turn of a minute. If Redis can't count, requests go through rather than everyone being turned away. Refused requests are counted in `semcache_rate_limited_total`. Behind a reverse proxy every request comes from the proxy's address, so run uvicorn with `--proxy-headers --forwarded-allow-ips=<proxy address>` to limit the real clients.

**Prometheus.** `GET /metrics` exports the counters behind the dashboard: requests, lookups, hits, misses, verifier rejections, merged duplicates, answers not stored, dollars saved and spent (model, embeddings, hit checks), tokens saved, hit and miss latency (as summaries, in seconds), stored and exact-only entries, the vectors in this process's index, the threshold and the model. Names start with `semcache_`. The hit rate is `rate(semcache_hits_total[5m]) / rate(semcache_lookups_total[5m])`. The counters live in Redis, so every replica reports the same totals. `DELETE /api/cache?reset_metrics=true` sets them back to zero, which Prometheus treats as a counter reset. With `CACHE_API_KEY` set, the scraper needs the key too:

```yaml
scrape_configs:
  - job_name: semantic-cache
    metrics_path: /metrics
    authorization:
      credentials_file: /etc/prometheus/cache_api_key  # holds the CACHE_API_KEY value
    static_configs:
      - targets: ["cache:8000"]
```

```bash
curl -H "Authorization: Bearer $CACHE_API_KEY" -H "content-type: application/json" \
     -d '{"prompt": "What is semantic caching?"}' http://localhost:8000/v1/chat
```

Example response:

```json
{
  "response": "Semantic caching reduces cost and latency by ...",
  "cached": true,
  "similarity": 0.957,
  "matched_prompt": "What are the main benefits of semantic caching for LLM apps?",
  "model": "claude-opus-5-5",
  "cost_usd": 0.00005,
  "saved_usd": 0.0142,
  "latency_ms": 812.4,
  "verification": "passed",
  "coalesced": false
}
```

`verification` is `"passed"` (Haiku confirmed the match), `"skipped_exact"` (same prompt text), `"rejected"` (Haiku said no, so Claude answered) or `null` (no candidate was checked).

**Streaming.** With `"stream": true` the answer comes back as server-sent events (`text/event-stream`), so a chat UI can show it as Claude writes it:

```bash
curl -N -H "Authorization: Bearer $CACHE_API_KEY" -H "content-type: application/json" \
     -d '{"prompt": "What is semantic caching?", "stream": true}' http://localhost:8000/v1/chat
```

```text
event: start
data: {"cached": false}

event: delta
data: {"text": "Semantic caching "}

event: delta
data: {"text": "reduces cost and latency by ..."}

event: done
data: {"response": "Semantic caching reduces cost and latency by ...", "cached": false, ...}
```

- `start` says whether the answer comes from the cache. On a miss it is sent with the first text from Claude.
- `delta` carries text. A hit, or a copy of a request that is already in flight, sends the whole answer in one `delta`.
- `done` carries the same object as a request without `stream`, with cost, savings and `entry_id`.
- `error` (`{"detail": "..."}`) is sent if Claude fails after text has gone out. An error before any text gets the same status code as without streaming, and a bad request still gets a 422.

The answer is stored only when Claude finishes it (`end_turn`). If the client disconnects mid-answer, the Claude call is cancelled and nothing is stored. Its spend is not counted either, because the token counts only arrive at the end. If the client disconnects after Claude has finished, the answer is still stored and counted. If Claude's safety check declines partway through and the fallback model finishes the answer, the client gets the whole text, but it is not stored or shared with identical requests waiting on it: half of it comes from a declined attempt.

## Configuration

All settings come from environment variables (see `.env.example`):

| Variable | Default | Notes |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.92` | Higher means fewer but safer hits. Tune it on your own traffic: log a sample of hits and check the answers really fit. |
| `CACHE_TTL_SECONDS` | `604800` | `0` disables expiry. Keep it short for time-sensitive answers. |
| `PRUNE_INTERVAL_SECONDS` | `600` | How often expired or evicted entries are dropped from the in-memory index and the entry count. `0` disables it. |
| `CLAUDE_MODEL` / `CLAUDE_EFFORT` | `claude-opus-5-5` / `medium` | Effort is `low`…`max`. |
| `LLM_INPUT_PRICE_PER_MTOK` / `LLM_OUTPUT_PRICE_PER_MTOK` | `4.00` / `20.00` | Used to price misses and savings. Update them if you change model or prices change. |
| `EMBEDDING_MODEL` / `EMBEDDING_PRICE_PER_MTOK` | `text-embedding-3-small` / `0.02` | |
| `VERIFY_HITS` | `true` | Check every non-identical hit with a small model before serving it. Turning it off brings back wrong answers to "opposite" questions. |
| `VERIFIER_MODEL` / `VERIFIER_EFFORT` | `claude-haiku-5-5` / `low` | |
| `VERIFIER_INPUT_PRICE_PER_MTOK` / `VERIFIER_OUTPUT_PRICE_PER_MTOK` | `0.10` / `0.50` | Claude Haiku 5.5 list prices for prompts up to 100K tokens. |
| `REDIS_URL` | `redis://localhost:6379/0` | |
| `RATE_LIMIT_PER_MINUTE` | `0` | Chat requests one client (IP address) may send per minute before getting 429. `0` means no limit. |
| `CACHE_API_KEY` | empty | When set, chat, metrics and clearing the cache need `Authorization: Bearer <key>`. Empty leaves them open, so set it on any server others can reach. A long random value works: `python -c "import secrets; print(secrets.token_urlsafe(32))"`. |

Claude calls enable server-side **refusal fallbacks** (`fallbacks="default"`). If a safety classifier declines a request, it is retried on a fallback model inside the same call. Savings are still priced at the configured model's rates.

## Tests

```bash
pytest -q
```

The suite runs with no API keys and no Redis server: it uses fakeredis, a deterministic embedder and fake SDK clients. It covers hits and misses, namespace scoping, threshold overrides, not caching refusals or truncated answers, TTL expiry, rebuilding the index after a restart, pruning expired entries from the index (nothing removed when Redis fails, emptied namespaces dropped, the loop surviving a failed sweep), metrics, the HTTP API, hit verification (passed, rejected, skipped for exact repeats, verifier failure), the exact-repeat shortcut (no embedding call, works while OpenAI is down, namespace-scoped, TTL, cleared with the cache), merging concurrent duplicates (one model call for five copies, different prompts kept apart, the leader failing, being cancelled or getting an uncacheable answer), falling back to the model when embeddings or Redis fail, storing answers for exact repeats while embeddings are down (kept out of FAISS and the index rebuild, TTL, cleared with the cache), counting stored entries (including exact-only ones, after expiry and after a restart), the Prometheus export (read back with the official parser: values after a miss and a hit, types, every stored counter exported, reset, key, small dollar amounts, label escaping), the API key check (missing, wrong, wrong scheme or non-ASCII keys refused before Claude is called; health and the dashboard page left open), streaming (a miss sent in pieces then stored, a hit in one piece, a client that disconnects midway or after the answer finished, errors before and after the first text, answers a fallback finished, merged requests while one streams, event framing with newlines in the text, the key), and the request shape sent to OpenAI and Anthropic, including where a fallback lands in a streamed answer.

### Live check

`scripts/live_check.py` runs the app against the real OpenAI and Anthropic APIs and checks what it reports, in three runs:

1. **Answers expire.** With a 20-second TTL, a stored answer is counted and indexed, then leaves both.
2. **Embedding outage.** With the OpenAI key swapped for an invalid one, a miss is still answered, an exact repeat comes from the cache, the hit rate counts the misses, and the answers are kept for exact repeats only.
3. **Restart, then streaming.** The answers from run 2 are still counted. Then, with embeddings back, a request with `"stream": true` arrives in several pieces, the final event carries the same text, the answer is stored and indexed, and a repeat streams from the cache in one piece.

```bash
python scripts/live_check.py --fakeredis                          # no Redis server needed
python scripts/live_check.py --redis-url redis://localhost:6379/0  # a real Redis
```

It needs `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`, from the environment or `.env`. It makes four short Claude calls at low effort, well under one cent in total, and stops before any call if a key is missing. It starts the app itself on port 8020 (`--port` to change it), runs it with a random `CACHE_API_KEY` of its own (so the key check is exercised too), writes under a key prefix of its own and deletes those keys at the end, so an existing cache is left alone. With `--fakeredis`, Redis's own expiry and eviction are fakeredis's, so use a real Redis to check those.

## Limits and next steps

- **One process per cache.** The FAISS index and the map of in-flight requests live in memory, so run a single uvicorn worker (as the Dockerfile does) or one cache service per replica. For a shared index, move vectors to Redis Stack / RediSearch vector search.
- **Exact search.** `IndexFlatIP` is exact and fine up to roughly a few hundred thousand entries per namespace. Beyond that, switch to `IndexHNSWFlat` or IVF.
- **Answers stored during an embedding outage stay exact-only.** They have no embedding, so a reworded prompt never matches them. The dashboard counts them in "cached entries" and shows how many there are. They are not embedded later, because an exact repeat is served before any embedding call; they expire with the TTL like any entry. If Redis evicts one early to free memory, it stops being counted the next time its prompt is asked, or at the next sweep.
- **Not every prompt should be cached.** Leave personalised or time-sensitive requests out with `bypass_cache: true`.

## License

MIT
