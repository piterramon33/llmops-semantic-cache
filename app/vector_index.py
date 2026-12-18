"""Step 02 - nearest-neighbour search over cached prompt embeddings with FAISS.

One exact inner-product index per cache namespace (model + system prompt + prior turns), so a
prompt can only ever match prompts that were asked in the same context. Vectors are unit length,
so the inner product is the cosine similarity.

The index lives in process memory and is rebuilt from Redis on startup; Redis is the source of
truth. Run the API with a single worker (or put one cache service behind your gateway).
"""

from __future__ import annotations

import threading

import faiss
import numpy as np


class VectorIndex:
    def __init__(self, dim: int, omp_threads: int = 1) -> None:
        # The cache searches one vector at a time. Spinning up FAISS's OpenMP thread pool for a
        # single query costs hundreds of ms on some machines; one thread answers in microseconds.
        # Note: this setting is process-wide.
        if omp_threads > 0:
            faiss.omp_set_num_threads(omp_threads)
        self.dim = dim
        self._indexes: dict[str, faiss.IndexIDMap] = {}
        self._lock = threading.Lock()

    def _index_for(self, namespace: str) -> faiss.IndexIDMap:
        index = self._indexes.get(namespace)
        if index is None:
            index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))
            self._indexes[namespace] = index
        return index

    def add(self, namespace: str, entry_id: int, vector: np.ndarray) -> None:
        vec = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if vec.shape[1] != self.dim:
            raise ValueError(f"expected a {self.dim}-d vector, got {vec.shape[1]}")
        with self._lock:
            self._index_for(namespace).add_with_ids(vec, np.array([entry_id], dtype=np.int64))

    def search(self, namespace: str, vector: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        """Return up to k (entry_id, cosine_similarity) pairs, best first."""
        with self._lock:
            index = self._indexes.get(namespace)
            if index is None or index.ntotal == 0:
                return []
            query = np.asarray(vector, dtype=np.float32).reshape(1, -1)
            scores, ids = index.search(query, min(k, index.ntotal))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def remove(self, namespace: str, entry_id: int) -> None:
        self.remove_many(namespace, [entry_id])

    def remove_many(self, namespace: str, entry_ids: list[int]) -> int:
        """Remove ids from one namespace in a single pass (a flat index compacts on every removal).
        A namespace left empty is dropped, since every new conversation turn creates one."""
        with self._lock:
            index = self._indexes.get(namespace)
            if index is None or not entry_ids:
                return 0
            removed = int(index.remove_ids(np.array(entry_ids, dtype=np.int64)))
            if index.ntotal == 0:
                del self._indexes[namespace]
            return removed

    def ids(self) -> dict[str, list[int]]:
        """A snapshot of every entry id held, by namespace."""
        with self._lock:
            return {ns: faiss.vector_to_array(index.id_map).tolist() for ns, index in self._indexes.items()}

    def clear(self) -> None:
        with self._lock:
            self._indexes.clear()

    @property
    def size(self) -> int:
        with self._lock:
            return sum(index.ntotal for index in self._indexes.values())

    @property
    def namespaces(self) -> int:
        with self._lock:
            return len(self._indexes)
