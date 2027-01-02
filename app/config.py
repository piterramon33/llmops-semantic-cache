"""Runtime configuration, read from environment variables (or a .env file)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Infrastructure ---------------------------------------------------
    redis_url: str = "redis://localhost:6379/0"
    redis_prefix: str = "semcache"
    # When set, /v1/chat, /api/metrics, /metrics and /api/cache need "Authorization: Bearer <key>".
    # Empty leaves them open: fine on your own machine, not on a server others can reach.
    cache_api_key: str = ""
    # Chat requests one client (one IP address) may send per minute; over it, 429. 0 turns the limit off.
    rate_limit_per_minute: int = Field(default=0, ge=0)

    # --- Embeddings (OpenAI) ----------------------------------------------
    # "openai" for production; "hashing" is an offline bag-of-words embedder for demos and tests.
    embedder: str = Field(default="openai", pattern="^(openai|hashing)$")
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    # USD per 1M input tokens. Check https://openai.com/api/pricing and override if it changes.
    embedding_price_per_mtok: float = 0.02

    # --- LLM (Claude) -----------------------------------------------------
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = Field(default="medium", pattern="^(low|medium|high|xhigh|max)$")
    claude_max_tokens: int = 16000
    # USD per 1M tokens for claude_model. Defaults are Claude Opus 5.5 list prices.
    llm_input_price_per_mtok: float = 4.00
    llm_output_price_per_mtok: float = 20.00

    # --- Hit verification (Claude Haiku) ----------------------------------
    # Before serving a semantic hit, a small model checks that the cached answer really answers the
    # new prompt (embeddings score "drawbacks of X" almost the same as "benefits of X"). Exact repeats
    # skip the check. If the verifier fails, the model answers - a wrong cached answer is never served.
    verify_hits: bool = True
    verifier_model: str = "claude-haiku-5-5"
    verifier_effort: str = Field(default="low", pattern="^(low|medium|high|xhigh|max)$")
    # USD per 1M tokens for verifier_model. Defaults are Claude Haiku 5.5 list prices (prompts up to 100K tokens).
    verifier_input_price_per_mtok: float = 0.10
    verifier_output_price_per_mtok: float = 0.50

    # --- Cache behaviour --------------------------------------------------
    similarity_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    cache_ttl_seconds: int = 7 * 24 * 3600  # 0 disables expiry
    # How often to drop expired or evicted entries from the in-memory FAISS index; 0 disables it.
    prune_interval_seconds: int = Field(default=600, ge=0)
    recent_events: int = 200  # how many request events the dashboard keeps
    faiss_threads: int = 1  # OpenMP threads for FAISS; 1 is fastest for single-query search


@lru_cache
def get_settings() -> Settings:
    return Settings()
