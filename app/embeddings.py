"""Step 01 - turn every incoming prompt into a unit-length vector.

Vectors are L2-normalised so that an inner-product search in FAISS is a cosine-similarity search.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Embedding:
    vector: np.ndarray  # shape (dim,), float32, L2-normalised
    tokens: int  # tokens billed by the embedding provider


class Embedder(Protocol):
    dim: int
    price_per_mtok: float

    async def embed(self, text: str) -> Embedding: ...


def normalize(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class OpenAIEmbedder:
    """Embeds text with the OpenAI embeddings API (default: text-embedding-3-small)."""

    def __init__(self, model: str, dim: int, price_per_mtok: float, client=None) -> None:
        self.model = model
        self.dim = dim
        self.price_per_mtok = price_per_mtok
        if client is None:
            # Imported only when it's needed: tests pass a fake and skip the SDK import (it's slow).
            from openai import AsyncOpenAI

            # Fail fast: if embeddings are down the cache steps aside and the model answers directly,
            # so SDK retry back-offs here would only add latency (measured: 3.2 s vs 0.35 s on a 429).
            client = AsyncOpenAI(timeout=5.0, max_retries=0)
        self._client = client

    async def embed(self, text: str) -> Embedding:
        response = await self._client.embeddings.create(model=self.model, input=text, dimensions=self.dim)
        vector = normalize(np.array(response.data[0].embedding, dtype=np.float32))
        return Embedding(vector=vector, tokens=response.usage.total_tokens)


class HashingEmbedder:
    """Offline, deterministic bag-of-words embedder.

    It is not semantic, but texts that share most of their words land close together, which is
    enough for tests and for running the service without an OpenAI key (EMBEDDER=hashing).
    """

    _token = re.compile(r"[a-z0-9áéíóúñü]+")

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.price_per_mtok = 0.0

    async def embed(self, text: str) -> Embedding:
        words = self._token.findall(text.lower())
        vec = np.zeros(self.dim, dtype=np.float32)
        for word in words:
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        return Embedding(vector=normalize(vec), tokens=len(words))
