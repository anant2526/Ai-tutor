"""The HTTP API. Start it with: python -m uvicorn api.main:app"""
from __future__ import annotations

import asyncio
import hmac
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from threading import Lock
from typing import List, Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from answering.llm import LLMError, get_llm
from answering.service import AnswerService
from connectors import get_connector
from connectors.base import DOCX, GOOGLE_DOC, MARKDOWN, PDF, TEXT
from core.config import ROOT, Settings
from embedding.embedder import get_embedder
from pipeline.sync import SyncManager
from search.store import Store
from search.vectors import get_vector_index

from .schemas import AskRequest, AskResponse, Document, SyncJob

TYPES = {"pdf": [PDF], "doc": [DOCX, GOOGLE_DOC], "text": [TEXT, MARKDOWN]}


class LazyEmbedder:
    """Loads the model at the first use, so that the server itself starts at once."""

    def __init__(self, settings):
        self.settings, self.model, self.lock = settings, None, Lock()

    def _load(self):
        with self.lock:
            if self.model is None:
                self.model = get_embedder(self.settings)
            return self.model

    def documents(self, texts):
        return self._load().documents(texts)

    def query(self, text):
        return self._load().query(text)


def utc(moment: Optional[datetime]) -> Optional[str]:
    """The same form that Google uses, so that times can be compared as text."""
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def create_app(settings: Optional[Settings] = None, new_connector=None, embedder=None, llm=None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = Store(settings.path(settings.data_dir))
        vectors = get_vector_index(settings)
        await asyncio.to_thread(lambda: vectors.rebuild(*store.all_vectors(settings.signature)))
        model, chat = embedder or LazyEmbedder(settings), llm or get_llm(settings)
        app.state.store = store
        app.state.answers = AnswerService(settings, store, vectors, model, chat)
        app.state.sync = SyncManager(settings, store, vectors, model, new_connector or (lambda: get_connector(settings)))

        async def repeat():
            while True:
                app.state.sync.start()
                await asyncio.sleep(settings.sync_every_minutes * 60)
        timer = asyncio.create_task(repeat()) if settings.sync_every_minutes > 0 else None
        yield
        for task in (timer, app.state.sync.task):
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        await chat.close()
        store.close()

    app = FastAPI(title="Drive RAG", description="Ask questions about the documents in a Google Drive.",
                  lifespan=lifespan)

    def check_key(x_api_key: str = Header("")):
        if settings.api_key and not hmac.compare_digest(x_api_key.encode(), settings.api_key.encode()):
            raise HTTPException(401, "Missing or wrong X-API-Key header")
    protected = [Depends(check_key)]

    @app.exception_handler(LLMError)
    async def llm_error(request: Request, e: LLMError):
        return JSONResponse(status_code=503, content={"detail": str(e)})

    @app.exception_handler(httpx.HTTPError)
    async def server_error(request: Request, e: httpx.HTTPError):
        return JSONResponse(status_code=503, content={"detail": "The embedding or search server cannot be reached."})

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(ROOT / "web" / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "connector": settings.connector, "llm": app.state.answers.llm.name,
                "embeddings": settings.embed_model if settings.embed_provider != "hash" else "hash (tests only)",
                "vector_store": settings.vector_store}

    @app.post("/sync-drive", response_model=SyncJob, status_code=202, dependencies=protected)
    async def sync_drive(response: Response, wait: bool = False, allow_empty: bool = False):
        """Fetch new and changed files. Answers at once with a job; `wait=true` answers when it is finished."""
        manager = app.state.sync
        job = manager.start(allow_empty)
        if wait:
            await asyncio.shield(manager.task)
            response.status_code = 200 if job.status == "done" else 502
        return asdict(job)

    @app.get("/sync-drive/{job_id}", response_model=SyncJob, dependencies=protected)
    async def sync_status(job_id: str):
        job = app.state.sync.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown job")
        return asdict(job)

    @app.post("/ask", response_model=AskResponse, dependencies=protected)
    async def ask(body: AskRequest):
        """Answer a question from the synced documents, with sources."""
        f = body.filters
        filters = {"file_name": f.file_name, "doc_id": f.doc_id, "mime_types": TYPES.get(f.file_type or ""),
                   "modified_after": utc(f.modified_after), "modified_before": utc(f.modified_before)}
        return await app.state.answers.ask(body.query, filters, body.top_k or settings.top_k, body.use_cache)

    @app.get("/documents", response_model=List[Document], dependencies=protected)
    def documents():
        return app.state.store.documents()

    return app


app = create_app()
