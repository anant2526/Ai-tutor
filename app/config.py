"""All settings live here. Override any of them with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Models (run locally by Ollama)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # test the plumbing without Ollama

# Chunking
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))

EMBED_BATCH = int(os.getenv("EMBED_BATCH", "32"))  # chunks sent to Ollama in one request

# Retrieval. These cut-offs are starting guesses: run scripts/calibrate.py, then set your own.
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.45"))          # best chunk below this => refuse
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.40"))  # best image below this => no image

# Limits and folders
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "500"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
STATIC_DIR = ROOT / "static"
IMAGE_DIR = STATIC_DIR / "images"          # the diagrams supplied with the assignment
IMAGES_JSON = ROOT / "data" / "images.json"  # what each of them shows
