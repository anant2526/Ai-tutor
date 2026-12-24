"""The only file that talks to a model. Swap Ollama for another provider here."""
import hashlib
import json
import re

import httpx
import numpy as np

from . import config as C
from .search import words


def _fake_embed(text: str) -> np.ndarray:
    """Offline stand-in: counts words into 256 buckets. Good for tests, bad for real search."""
    text = re.sub(r"^search_(document|query): ", "", text)
    v = np.zeros(256, dtype="float32")
    for w in re.findall(r"[a-z]{4,}", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
    return v


def _copy_best_sentences(user: str) -> str:
    """Offline stand-in for the LLM: the sentences of the context that share most words with the
    question, in book order. Nothing is written or explained, only copied."""
    context, question = user.split("CONTEXT:\n", 1)[1].rsplit("\n\nQUESTION: ", 1)
    context = re.sub(r"^\[.*\]$", "", context, flags=re.M)
    sentences = [" ".join(s.split()) for s in re.split(r"(?<!Fig\.)(?<=[.!?])\s+(?=[A-Z])", context)]
    sentences = list(dict.fromkeys(s for s in sentences if 6 <= len(s.split()) <= 45))
    asked = set(words(question.split("\n\nANSWER:")[0]))
    best = sorted(sentences, key=lambda s: -len(asked & set(words(s))))[:3]
    return " ".join(s for s in sentences if s in best) or context.strip()[:300]


def embed(texts: list[str], on_progress=lambda done, total: None) -> np.ndarray:
    """Texts -> matrix of shape (number of texts, vector size).

    Every row is scaled to length 1, so a plain dot product equals cosine similarity.
    nomic-embed-text needs a prefix on each text: 'search_document: ' for stored text
    and 'search_query: ' for questions. The callers add it.
    """
    if not texts:
        return np.zeros((0, 1), dtype="float32")
    rows = []
    for i in range(0, len(texts), C.EMBED_BATCH):
        part = texts[i : i + C.EMBED_BATCH]
        if C.FAKE_MODELS:
            rows += [_fake_embed(t) for t in part]
        else:
            r = httpx.post(
                f"{C.OLLAMA_URL}/api/embed",
                json={"model": C.EMBED_MODEL, "input": part},
                timeout=120,
            )
            r.raise_for_status()
            rows += r.json()["embeddings"]
        on_progress(len(rows), len(texts))
    m = np.array(rows, dtype="float32")
    length = np.linalg.norm(m, axis=1, keepdims=True)
    length[length == 0] = 1  # avoid dividing by zero
    return m / length


def chat(system: str, user: str) -> str:
    if C.FAKE_MODELS:
        return _copy_best_sentences(user)
    r = httpx.post(
        f"{C.OLLAMA_URL}/api/chat",
        timeout=180,
        json={
            "model": C.CHAT_MODEL,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096},  # low temperature = less creative
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def fill_plan(system: str, user: str, schema: dict) -> dict:
    """Ask the model for JSON in a fixed shape. An unusable reply becomes an empty plan."""
    if C.FAKE_MODELS:
        return {}
    r = httpx.post(
        f"{C.OLLAMA_URL}/api/chat",
        timeout=180,
        json={
            "model": C.CHAT_MODEL,
            "stream": False,
            "format": schema,  # Ollama only lets the model write JSON of this shape
            "options": {"temperature": 0, "num_ctx": 4096},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
    )
    r.raise_for_status()
    try:
        plan = json.loads(r.json()["message"]["content"])
    except ValueError:
        return {}
    return plan if isinstance(plan, dict) else {}
