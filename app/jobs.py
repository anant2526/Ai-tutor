"""Processes uploads one at a time in the background and remembers how far each one is.

One at a time on purpose: PyMuPDF must not run in two threads, and two PDFs embedded together
would only slow each other down.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from . import chunker, images, rag, reader, store

_worker = ThreadPoolExecutor(max_workers=1)
_lock = Lock()
_jobs: dict = {}  # topicId -> {"stage", "percent", "future"}


def start(topic_id: str, path: str) -> Future:
    """Starts processing the PDF at path, or joins the job if this PDF is already running."""
    with _lock:
        job = _jobs.get(topic_id)
        if job and not job["future"].done():
            Path(path).unlink(missing_ok=True)  # the first upload has its own copy
            return job["future"]
        job = _jobs[topic_id] = {"stage": "Waiting", "percent": 0}
        job["future"] = _worker.submit(_process, topic_id, path, job)
        return job["future"]


def _process(topic_id: str, path: str, job: dict) -> None:
    def progress(stage, first, last):
        def update(done, total):
            job.update(stage=stage, percent=first + (last - first) * done // max(total, 1))
        return update

    try:
        pages, found = reader.read_pdf(path, parallel=True, on_progress=progress("Reading pages", 0, 40))
        chunks = chunker.chunk_pages(pages)
        if not chunks:
            raise ValueError("No usable text found")
        chapter = " ".join(p["text"].replace("\n", " ") for p in pages)
        found += images.supplied_images(chapter)
        vectors = rag.embed_chunks(chunks, progress("Learning the text", 40, 95))
        store.save(topic_id, pages[-1]["page"], chunks, vectors, found, images.embed_images(found))
    finally:
        Path(path).unlink(missing_ok=True)


def state(topic_id: str):
    """None if unknown, else {"stage", "percent", "error"}. error is set once it has failed."""
    job = _jobs.get(topic_id)
    if job is None:
        return None
    error = job["future"].exception() if "future" in job and job["future"].done() else None
    return {"stage": job["stage"], "percent": job["percent"], "error": error}
