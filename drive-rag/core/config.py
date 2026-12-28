"""All settings in one place. Set them in a .env file or as environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# On macOS, PyTorch and FAISS each bring their own copy of the OpenMP library.
# Without this line Python can stop with "OMP: Error #15".
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name, default))


def number(name: str, default, kind=int):
    return field(default_factory=lambda: kind(os.getenv(name, default)))


@dataclass
class Settings:
    # Where documents come from: "gdrive", or "local" to try the app without a Google account
    connector: str = env("CONNECTOR", "gdrive")
    drive_folder_id: str = env("GDRIVE_FOLDER_ID", "")  # empty = every file the account can see
    service_account_file: str = env("GOOGLE_SERVICE_ACCOUNT_FILE", "")
    oauth_client_file: str = env("GOOGLE_OAUTH_CLIENT_FILE", "secrets/credentials.json")
    oauth_token_file: str = env("GOOGLE_OAUTH_TOKEN_FILE", "secrets/token.json")
    local_folder: str = env("LOCAL_FOLDER", "sample_docs")
    max_file_mb: int = number("MAX_FILE_MB", 50)
    downloads_at_once: int = number("DOWNLOADS_AT_ONCE", 5)
    sync_every_minutes: int = number("SYNC_EVERY_MINUTES", 0)  # 0 = only when asked

    # Chunks. MiniLM reads at most 256 tokens, which is about 190 English words.
    chunk_words: int = number("CHUNK_WORDS", 150)
    overlap_words: int = number("OVERLAP_WORDS", 30)

    # Embeddings: "sentence-transformers", "ollama", or "hash" (tests only)
    embed_provider: str = env("EMBED_PROVIDER", "sentence-transformers")
    embed_model: str = env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embed_batch: int = number("EMBED_BATCH", 32)
    ollama_url: str = env("OLLAMA_URL", "http://localhost:11434")

    # Search: "faiss" or "opensearch"
    vector_store: str = env("VECTOR_STORE", "faiss")
    opensearch_url: str = env("OPENSEARCH_URL", "http://localhost:9200")
    opensearch_index: str = env("OPENSEARCH_INDEX", "drive-chunks")
    top_k: int = number("TOP_K", 5)
    min_score: float = number("MIN_SCORE", 0.25, float)  # best similarity below this = no answer

    # Answers: any OpenAI-compatible server (Ollama, Gemini, Groq, OpenAI ...).
    # LLM_MODEL=none copies the best sentences instead of asking a model.
    llm_base_url: str = env("LLM_BASE_URL", "http://localhost:11434/v1")
    llm_model: str = env("LLM_MODEL", "llama3.2:3b")
    llm_api_key: str = env("LLM_API_KEY", "")

    data_dir: str = env("DATA_DIR", "data")
    api_key: str = env("API_KEY", "")  # when set, every request needs the header X-API-Key

    def path(self, name: str) -> Path:
        """Relative paths start at the project folder, wherever the app is started from."""
        return ROOT / name

    @property
    def signature(self) -> str:
        """Changes when stored chunks no longer fit the settings, so everything is redone."""
        return f"v1|{self.embed_provider}|{self.embed_model}|{self.chunk_words}|{self.overlap_words}"
