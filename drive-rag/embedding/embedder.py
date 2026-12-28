"""Text -> vectors of length 1, so that a dot product is the cosine similarity."""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import httpx
import numpy as np

from core.config import Settings


class Embedder(Protocol):
    def documents(self, texts: list[str]) -> np.ndarray: ...

    def query(self, text: str) -> np.ndarray: ...


def normalise(vectors) -> np.ndarray:
    m = np.asarray(vectors, dtype="float32")
    length = np.linalg.norm(m, axis=1, keepdims=True)
    length[length == 0] = 1
    return m / length


class SentenceTransformerEmbedder:
    def __init__(self, model: str, batch: int):
        from sentence_transformers import SentenceTransformer  # slow import, so only when used
        self.model = SentenceTransformer(model)
        self.batch = batch
        # BGE models were trained with this sentence in front of questions.
        self.prefix = "Represent this sentence for searching relevant passages: " if "bge" in model.lower() else ""

    def documents(self, texts):
        return normalise(self.model.encode(texts, batch_size=self.batch, show_progress_bar=False))

    def query(self, text):
        return self.documents([self.prefix + text])[0]


class OllamaEmbedder:
    def __init__(self, model: str, batch: int, url: str, transport=None):
        self.model, self.batch, self.url = model, batch, url
        self.client = httpx.Client(timeout=120, transport=transport)
        self.nomic = "nomic" in model.lower()  # this model needs a prefix on every text

    def _embed(self, texts):
        rows = []
        for i in range(0, len(texts), self.batch):
            r = self.client.post(f"{self.url}/api/embed", json={"model": self.model, "input": texts[i : i + self.batch]})
            r.raise_for_status()
            rows += r.json()["embeddings"]
        return normalise(rows)

    def documents(self, texts):
        return self._embed([f"search_document: {t}" for t in texts] if self.nomic else texts)

    def query(self, text):
        return self._embed([f"search_query: {text}" if self.nomic else text])[0]


class HashEmbedder:
    """Counts words into 512 buckets. For tests only: it knows words, not their meaning."""

    def documents(self, texts):
        m = np.zeros((len(texts), 512), dtype="float32")
        for row, text in zip(m, texts):
            for word in re.findall(r"[a-z]{4,}", text.lower()):
                row[int(hashlib.md5(word[:6].encode()).hexdigest(), 16) % 512] += 1
        return normalise(m)

    def query(self, text):
        return self.documents([text])[0]


def get_embedder(settings: Settings) -> Embedder:
    if settings.embed_provider == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embed_model, settings.embed_batch)
    if settings.embed_provider == "ollama":
        return OllamaEmbedder(settings.embed_model, settings.embed_batch, settings.ollama_url)
    if settings.embed_provider == "hash":
        return HashEmbedder()
    raise ValueError(f"Unknown EMBED_PROVIDER: {settings.embed_provider}")
