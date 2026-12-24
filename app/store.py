"""Saves each uploaded chapter in data/<topicId>/ so it survives a server restart."""
import hashlib
import json
import re

import numpy as np

from . import config as C
from .search import KeywordIndex

_cache = {}
KEEP = 5  # chapters kept in memory; older ones are read from disk again when needed


# Raise this when extraction or chunking code changes, so old saved topics are not reused.
VERSION = 8


def _model_name() -> str:
    return "fake" if C.FAKE_MODELS else C.EMBED_MODEL


def make_topic_id(file) -> str:
    """Same PDF + same settings = same id, so uploading a file twice does not redo the work."""
    settings = f"v{VERSION}|{_model_name()}|{C.CHUNK_WORDS}|{C.OVERLAP_WORDS}"
    digest = hashlib.sha256(settings.encode())
    while part := file.read(1024 * 1024):  # 1 MB at a time, so a big PDF never fills the memory
        digest.update(part)
    return digest.hexdigest()[:12]


def _folder(topic_id: str):
    # The id comes from the browser, so never trust it: this blocks '../../etc'.
    if not re.fullmatch(r"[A-Za-z0-9]{1,32}", topic_id):
        raise ValueError("Invalid topicId")
    return C.DATA_DIR / topic_id


def save(topic_id, pages, chunks, vectors, figures, image_vectors) -> None:
    folder = _folder(topic_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images").mkdir(exist_ok=True)
    np.save(folder / "vectors.npy", vectors)
    np.save(folder / "image_vectors.npy", image_vectors)
    for f in (f for f in figures if "png" in f):  # supplied diagrams are already on disk
        (folder / "images" / f["filename"]).write_bytes(f["png"])
    metadata = [{k: v for k, v in f.items() if k != "png"} for f in figures]
    (folder / "images.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    # topic.json is written last, so its presence means the save finished.
    topic = {"model": _model_name(), "pages": pages, "chunks": chunks}
    (folder / "topic.json").write_text(json.dumps(topic, ensure_ascii=False), encoding="utf-8")
    _cache.pop(topic_id, None)


def load(topic_id: str):
    """Returns pages, chunks, vectors, images and image_vectors, or None if unknown."""
    folder = _folder(topic_id)
    if topic_id not in _cache:
        if not (folder / "topic.json").exists():
            return None
        topic = json.loads((folder / "topic.json").read_text(encoding="utf-8"))
        topic["vectors"] = np.load(folder / "vectors.npy")
        topic["images"] = json.loads((folder / "images.json").read_text(encoding="utf-8"))
        topic["image_vectors"] = np.load(folder / "image_vectors.npy")
        topic["index"] = KeywordIndex(topic["chunks"])
        _cache[topic_id] = topic
        while len(_cache) > KEEP:
            _cache.pop(next(iter(_cache)), None)
        return topic if topic["model"] == _model_name() else None
    topic = _cache.get(topic_id) or {"model": None}
    # Vectors from two different models cannot be compared, so ask for a fresh upload.
    return topic if topic["model"] == _model_name() else None


def image_path(topic_id: str, filename: str):
    path = _folder(topic_id) / "images" / filename
    # Only names we created ourselves, never a path from the browser.
    return path if re.fullmatch(r"fig_\d{3,}\.png", filename) and path.exists() else None
