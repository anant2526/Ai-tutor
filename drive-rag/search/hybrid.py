"""Search by meaning (vectors) and by words (BM25), combined into one ranking."""
from __future__ import annotations

from dataclasses import dataclass

from embedding.embedder import Embedder

from .store import Store
from .vectors import VectorIndex

CANDIDATES = 30


@dataclass
class Found:
    chunks: list[dict]      # best first, each with text and metadata
    top_score: float        # best cosine similarity, used to decide if there is an answer at all


def search(query: str, k: int, store: Store, vectors: VectorIndex, embedder: Embedder, filters=None) -> Found:
    allowed = store.matching_documents(filters or {})
    if allowed == []:
        return Found([], 0.0)
    by_meaning = vectors.search(embedder.query(query), CANDIDATES, allowed)
    by_words = store.keyword_search(query, CANDIDATES, allowed)

    # Reciprocal rank fusion: only positions count, because the two kinds of score cannot be compared.
    points: dict[int, float] = {}
    for ranking in ([i for i, _ in by_meaning], by_words):
        for place, i in enumerate(ranking):
            points[i] = points.get(i, 0) + 1 / (60 + place)
    best = sorted(points, key=points.get, reverse=True)[:k]
    details, similarity = store.chunks(best), dict(by_meaning)
    return Found([{**details[i], "score": round(similarity.get(i, 0.0), 3)} for i in best if i in details],
                 by_meaning[0][1] if by_meaning else 0.0)
