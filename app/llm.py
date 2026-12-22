"""The only file that talks to a model. Swap Ollama for another provider here."""
import hashlib
import re

import httpx
import numpy as np

from . import config as C


def _fake_embed(text: str) -> np.ndarray:
    """Offline stand-in: counts words into 256 buckets. Good for tests, bad for real search."""
    text = re.sub(r"^search_(document|query): ", "", text)
    v = np.zeros(256, dtype="float32")
    for w in re.findall(r"[a-z]{4,}", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
    return v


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
        # Echo the first retrieved chunk so the whole flow can be tested offline.
        return "[offline test mode] " + user.split("]\n", 1)[-1].split("\n")[0][:300]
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
