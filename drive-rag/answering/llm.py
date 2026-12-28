"""One small client for every OpenAI-compatible server: Ollama, Gemini, Groq, OpenAI ..."""
from __future__ import annotations

import re

import httpx

from core.config import Settings
from search.store import STOP


class LLMError(Exception):
    pass


class ChatModel:
    def __init__(self, settings: Settings, transport=None):
        self.name = settings.llm_model
        headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        self.client = httpx.AsyncClient(base_url=settings.llm_base_url.rstrip("/") + "/", headers=headers,
                                        timeout=180, transport=transport)

    async def answer(self, system: str, user: str) -> str:
        try:
            r = await self.client.post("chat/completions", json={
                "model": self.name, "temperature": 0.1,  # low: stay close to the documents
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            return (r.json()["choices"][0]["message"]["content"] or "").strip()
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            hint = {401: "Check LLM_API_KEY.", 404: f"Is the model {self.name} available there?",
                    429: "The provider's rate limit was reached. Try again in a minute."}.get(code, "")
            raise LLMError(f"The language model answered with error {code}. {hint}".strip()) from e
        except httpx.HTTPError as e:
            raise LLMError("The language model cannot be reached. If you use Ollama, start it.") from e
        except (KeyError, IndexError, ValueError) as e:
            raise LLMError("The language model sent an unexpected reply.") from e

    async def close(self):
        await self.client.aclose()


class SentencePicker:
    """LLM_MODEL=none: copies the sentences that share most words with the question. Writes nothing itself."""
    name = "none (copied sentences)"

    async def answer(self, system: str, user: str) -> str:
        passages, question = user.rsplit("\n\nQUESTION: ", 1)
        wanted = {w[:5] for w in re.findall(r"[a-z]{3,}", question.lower()) if w not in STOP}
        options = []
        for m in re.finditer(r"^\[(\d+)\][^\n]*\n(.+?)(?=\n\n\[\d+\]|\Z)", passages, re.S | re.M):
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", m[2]):
                hits = len(wanted & {w[:5] for w in re.findall(r"[a-z]{3,}", sentence.lower())})
                if hits:
                    options.append((hits, -int(m[1]), sentence.strip()))
        best = sorted(options, reverse=True)[:2]
        return " ".join(f"{s} [{-n}]" for _, n, s in best)

    async def close(self):
        pass


def get_llm(settings: Settings):
    return SentencePicker() if settings.llm_model.lower() == "none" else ChatModel(settings)
