"""Vector search. Two interchangeable stores with the same four methods."""
from __future__ import annotations

import json
from threading import RLock
from typing import Protocol

import httpx
import numpy as np

from core.config import Settings


class VectorIndex(Protocol):
    def add(self, doc_id: str, ids: list[int], vectors: np.ndarray) -> None: ...

    def delete(self, doc_id: str) -> None: ...

    def search(self, vector: np.ndarray, k: int, doc_ids=None) -> list[tuple[int, float]]: ...

    def rebuild(self, ids: list[int], doc_ids: list[str], vectors: np.ndarray) -> None: ...


class FaissIndex:
    """Exact search in memory. It is refilled from SQLite when the app starts."""

    def __init__(self):
        import faiss
        self.faiss = faiss
        faiss.omp_set_num_threads(1)  # enough here, and avoids a clash with PyTorch on macOS
        self.lock = RLock()
        self.index = None
        self.owned: dict[str, list[int]] = {}  # doc_id -> chunk ids

    def add(self, doc_id, ids, vectors):
        with self.lock:
            self.delete(doc_id)
            if not ids:
                return
            if self.index is None:
                self.index = self.faiss.IndexIDMap2(self.faiss.IndexFlatIP(vectors.shape[1]))
            self.index.add_with_ids(np.ascontiguousarray(vectors, "float32"), np.array(ids, "int64"))
            self.owned[doc_id] = list(ids)

    def delete(self, doc_id):
        with self.lock:
            ids = self.owned.pop(doc_id, None)
            if ids:
                self.index.remove_ids(np.array(ids, "int64"))

    def search(self, vector, k, doc_ids=None):
        with self.lock:
            if self.index is None or self.index.ntotal == 0:
                return []
            params = None
            if doc_ids is not None:
                allowed = [i for d in doc_ids for i in self.owned.get(d, [])]
                if not allowed:
                    return []
                params = self.faiss.SearchParameters(sel=self.faiss.IDSelectorBatch(np.array(allowed, "int64")))
            scores, ids = self.index.search(np.asarray([vector], "float32"), k, params=params)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def rebuild(self, ids, doc_ids, vectors):
        with self.lock:
            self.index, self.owned = None, {}
            if len(ids):
                self.index = self.faiss.IndexIDMap2(self.faiss.IndexFlatIP(vectors.shape[1]))
                self.index.add_with_ids(np.ascontiguousarray(vectors, "float32"), np.array(ids, "int64"))
                for i, d in zip(ids, doc_ids):
                    self.owned.setdefault(d, []).append(i)


class OpenSearchIndex:
    """The same on an OpenSearch server, for collections that are too big for memory."""

    def __init__(self, url: str, index: str, transport=None):
        self.index = index
        self.client = httpx.Client(base_url=url, timeout=30, transport=transport)

    def _call(self, method, path, **kwargs):
        r = self.client.request(method, path, **kwargs)
        r.raise_for_status()
        return r.json() if r.content else {}

    def _create(self, size: int):
        if self.client.head(f"/{self.index}").status_code == 200:
            return
        self._call("PUT", f"/{self.index}", json={
            "settings": {"index": {"knn": True}},
            "mappings": {"properties": {
                "doc_id": {"type": "keyword"},
                "embedding": {"type": "knn_vector", "dimension": size, "space_type": "cosinesimil",
                              "method": {"name": "hnsw", "engine": "lucene"}}}}})

    def _write(self, ids, doc_ids, vectors):
        for start in range(0, len(ids), 500):
            lines = []
            for i, d, v in list(zip(ids, doc_ids, vectors))[start : start + 500]:
                lines += [json.dumps({"index": {"_id": str(i)}}), json.dumps({"doc_id": d, "embedding": v.tolist()})]
            result = self._call("POST", f"/{self.index}/_bulk?refresh=true", content="\n".join(lines) + "\n",
                                headers={"Content-Type": "application/x-ndjson"})
            if result.get("errors"):
                raise RuntimeError("OpenSearch did not accept some chunks")

    def add(self, doc_id, ids, vectors):
        self.delete(doc_id)
        if ids:
            self._create(vectors.shape[1])
            self._write(ids, [doc_id] * len(ids), vectors)

    def delete(self, doc_id):
        self._call("POST", f"/{self.index}/_delete_by_query?refresh=true&ignore_unavailable=true",
                   json={"query": {"term": {"doc_id": doc_id}}})

    def search(self, vector, k, doc_ids=None):
        knn = {"vector": np.asarray(vector).tolist(), "k": k}
        if doc_ids is not None:
            knn["filter"] = {"terms": {"doc_id": list(doc_ids)}}
        found = self._call("POST", f"/{self.index}/_search?ignore_unavailable=true",
                           json={"size": k, "_source": False, "query": {"knn": {"embedding": knn}}})
        # Lucene reports (1 + cosine) / 2, so turn it back into the cosine.
        return [(int(h["_id"]), 2 * h["_score"] - 1) for h in found["hits"]["hits"]]

    def rebuild(self, ids, doc_ids, vectors):
        self._call("DELETE", f"/{self.index}?ignore_unavailable=true")
        if len(ids):
            self._create(vectors.shape[1])
            self._write(ids, doc_ids, vectors)


def get_vector_index(settings: Settings) -> VectorIndex:
    if settings.vector_store == "faiss":
        return FaissIndex()
    if settings.vector_store == "opensearch":
        return OpenSearchIndex(settings.opensearch_url, settings.opensearch_index)
    raise ValueError(f"Unknown VECTOR_STORE: {settings.vector_store}")
