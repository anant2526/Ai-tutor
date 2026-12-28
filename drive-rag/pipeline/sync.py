"""The sync: Drive -> parse -> chunk -> embed -> store, as an asynchronous pipeline.

    list files -> compare with the database -> download (several at once) -> queue -> process one by one

Incremental: only new and changed files are downloaded. Renamed files only get their new name.
Files that left the folder are removed. If the same text was embedded before, its vector is reused.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

import httpx

from connectors.base import Connector, ConnectorError, RemoteFile
from core.config import Settings
from embedding.embedder import Embedder
from processing.chunk import chunk
from processing.parse import ParseError, parse
from search.store import Store, now
from search.vectors import VectorIndex


@dataclass
class Job:
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "running"          # running, done or failed
    started_at: str = field(default_factory=now)
    seconds: float = 0
    found: int = 0
    to_process: int = 0
    processed: int = 0
    added: list = field(default_factory=list)
    updated: list = field(default_factory=list)
    renamed: list = field(default_factory=list)
    deleted: list = field(default_factory=list)
    unchanged: int = 0
    skipped: int = 0                 # file types that cannot be read
    failed: list = field(default_factory=list)  # {"file_name", "error"}
    chunks_embedded: int = 0
    chunks_reused: int = 0
    error: Optional[str] = None


class SyncManager:
    def __init__(self, settings: Settings, store: Store, vectors: VectorIndex, embedder: Embedder,
                 new_connector: Callable[[], Connector]):
        self.settings, self.store, self.vectors = settings, store, vectors
        self.embedder, self.new_connector = embedder, new_connector
        self.jobs: dict[str, Job] = {}
        self.task: Optional[asyncio.Task] = None
        self.current: Optional[Job] = None
        self.one_thread = ThreadPoolExecutor(1)  # PyMuPDF must not run in two threads at once

    def start(self, allow_empty: bool = False) -> Job:
        """Starts a sync. If one is already running, returns that one: two at once would only collide."""
        if self.task and not self.task.done():
            return self.current
        self.current = Job()
        self.jobs[self.current.job_id] = self.current
        while len(self.jobs) > 20:
            self.jobs.pop(next(iter(self.jobs)))
        self.task = asyncio.create_task(self._run(self.current, allow_empty))
        return self.current

    async def _run(self, job: Job, allow_empty: bool):
        begin = time.monotonic()
        connector = None
        try:
            connector = self.new_connector()
            await self._sync(job, connector, allow_empty)
            job.status = "done"
        except (ConnectorError, ValueError) as e:
            job.status, job.error = "failed", str(e)
        except httpx.HTTPError as e:
            job.status, job.error = "failed", f"The embedding or search server did not respond ({type(e).__name__})."
        except Exception as e:
            job.status, job.error = "failed", f"Unexpected error: {type(e).__name__}"
            raise
        finally:
            job.seconds = round(time.monotonic() - begin, 2)
            if connector:
                await connector.close()

    async def _sync(self, job: Job, connector: Connector, allow_empty: bool):
        listing = await connector.list_files()
        known = {d["doc_id"]: d for d in self.store.documents()}
        job.found, job.skipped = len(listing.files), listing.skipped
        if not listing.files and known and not allow_empty:
            raise ConnectorError("No readable files found, so nothing was deleted. Is the folder still shared? "
                                 "To empty the knowledge base on purpose, use allow_empty=true.")

        work = []
        for file in listing.files:
            old = known.pop(file.doc_id, None)
            if old is None or self._content_changed(file, old):
                work.append((file, old is None))
            elif (file.file_name, file.link, file.modified_time) != (old["file_name"], old["link"], old["modified_time"]):
                self.store.update_metadata(self._record(file, connector.source))
                if file.file_name != old["file_name"]:
                    job.renamed.append(file.file_name)
                else:
                    job.unchanged += 1
            else:
                job.unchanged += 1
        for doc_id, old in known.items():  # what is left was not in the listing any more
            self.store.delete_document(doc_id)
            await asyncio.to_thread(self.vectors.delete, doc_id)
            job.deleted.append(old["file_name"])

        job.to_process = len(work)
        waiting = asyncio.Queue()
        for item in work:
            waiting.put_nowait(item)
        ready = asyncio.Queue(maxsize=self.settings.downloads_at_once)  # a full queue pauses the downloads

        async def download():
            while not waiting.empty():
                file, is_new = waiting.get_nowait()
                try:
                    await ready.put((file, is_new, await connector.download(file)))
                except ConnectorError as e:
                    await ready.put((file, is_new, e))

        async def process():
            for _ in work:
                file, is_new, data = await ready.get()
                try:
                    if isinstance(data, ConnectorError):
                        raise data
                    await self._store_file(job, file, connector.source, data)
                    (job.added if is_new else job.updated).append(file.file_name)
                except (ConnectorError, ParseError) as e:  # one bad file must not stop the others
                    job.failed.append({"file_name": file.file_name, "error": str(e)})
                job.processed += 1

        tasks = [asyncio.create_task(process())]
        tasks += [asyncio.create_task(download()) for _ in range(min(self.settings.downloads_at_once, len(work)))]
        try:
            await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()

    def _content_changed(self, file: RemoteFile, old: dict) -> bool:
        if old["signature"] != self.settings.signature:
            return True  # other chunk size or embedding model
        if file.checksum and old["checksum"]:
            return file.checksum != old["checksum"]
        return file.modified_time != old["modified_time"]  # Google Docs have no checksum

    def _record(self, file: RemoteFile, source: str) -> dict:
        return {"doc_id": file.doc_id, "file_name": file.file_name, "source": source, "mime_type": file.mime_type,
                "modified_time": file.modified_time, "checksum": file.checksum, "link": file.link,
                "signature": self.settings.signature}

    async def _store_file(self, job: Job, file: RemoteFile, source: str, data: bytes):
        loop = asyncio.get_running_loop()
        blocks = await loop.run_in_executor(self.one_thread, parse, file.mime_type, data)
        chunks = chunk(blocks, self.settings.chunk_words, self.settings.overlap_words)
        vectors, new = await asyncio.to_thread(self._embed, [c.search_text for c in chunks])
        ids = await asyncio.to_thread(self.store.replace_document, self._record(file, source), chunks, vectors)
        await asyncio.to_thread(self.vectors.add, file.doc_id, ids, vectors)
        job.chunks_embedded += new
        job.chunks_reused += len(chunks) - new

    def _embed(self, texts: list[str]):
        """Vectors for the texts. Known texts come from the cache, the rest go to the model in batches."""
        import numpy as np
        model = f"{self.settings.embed_provider}|{self.settings.embed_model}"
        keys = [self.store.key(model, t) for t in texts]
        have = self.store.cached_vectors(keys)
        missing = {k: t for k, t in zip(keys, texts) if k not in have}
        if missing:
            fresh = dict(zip(missing, self.embedder.documents(list(missing.values()))))
            self.store.save_vectors(fresh)
            have.update(fresh)
        return np.array([have[k] for k in keys], dtype="float32"), len(missing)
