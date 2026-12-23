"""The front desk: receives requests, checks them, calls the other files, returns JSON."""
import os
import shutil
import tempfile
from typing import Annotated

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from . import config as C, guards, images, jobs, rag, store

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory=C.STATIC_DIR), name="static")


class ChatIn(BaseModel):
    topicId: str
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)]


@app.exception_handler(httpx.HTTPError)
async def model_error(request, exc):
    """Any Ollama problem becomes a clear 503 instead of a crash."""
    return JSONResponse(status_code=503, content={"detail": model_message(exc)})


def model_message(exc) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return "The AI model took too long to reply. Please try again."
    if isinstance(exc, httpx.HTTPStatusError):
        return f"Ollama returned an error. Are {C.CHAT_MODEL} and {C.EMBED_MODEL} both pulled?"
    return "The AI model isn't running. Start Ollama and try again."


def get_topic(topic_id: str) -> dict:
    try:
        topic = store.load(topic_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if topic is None:
        job = jobs.state(topic_id)
        if job and not job["error"]:
            raise HTTPException(409, "This PDF is still being read. Please wait a moment.")
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return topic


def with_url(topic_id: str, image: dict) -> dict:
    folder = "/static/images" if image.get("supplied") else f"/images/{topic_id}"
    return {**image, "url": f"{folder}/{image['filename']}"}


@app.get("/")
def home():
    return FileResponse(C.STATIC_DIR / "index.html")


@app.get("/health")
def health():
    """Which model answers. The page shows a note when no real model is in use."""
    return {"model": "none (offline mode)" if C.FAKE_MODELS else C.CHAT_MODEL, "offline": C.FAKE_MODELS}


def summary(topic_id: str, topic: dict) -> dict:
    return {"topicId": topic_id, "status": "ready", "pages": topic["pages"],
            "chunks": len(topic["chunks"]), "images": len(topic["images"]),
            "topics": guards.main_topics(c["section"] for c in topic["chunks"])}


# Plain 'def' (not 'async def'): FastAPI runs it in a thread, so a slow upload
# does not freeze the server for everyone else.
@app.post("/upload")
def upload(file: UploadFile = File(...), wait: bool = True):
    """wait=true answers when the PDF is ready. wait=false answers at once; then ask /status."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    size = file.file.seek(0, os.SEEK_END)
    file.file.seek(0)
    if size > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF is larger than {C.MAX_PDF_MB} MB")
    if file.file.read(4) != b"%PDF":  # a renamed .txt fails here
        raise HTTPException(400, "File is not a real PDF")

    file.file.seek(0)
    topic_id = store.make_topic_id(file.file)
    topic = store.load(topic_id)
    if topic is None:
        file.file.seek(0)
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as copy:
            shutil.copyfileobj(file.file, copy)
        job = jobs.start(topic_id, copy.name)
        if not wait:
            return {"topicId": topic_id, "status": "processing"}
        try:
            job.result()
        except ValueError as e:
            raise HTTPException(422, str(e))
        topic = store.load(topic_id)
    return summary(topic_id, topic)


@app.get("/status/{topic_id}")
def status(topic_id: str):
    """How far the reading of a PDF is: processing, ready or failed."""
    job = jobs.state(topic_id)
    if job and job["error"]:
        e = job["error"]
        message = (str(e) if isinstance(e, ValueError) else model_message(e) if isinstance(e, httpx.HTTPError)
                   else "Something went wrong while reading this PDF.")
        return {"topicId": topic_id, "status": "failed", "detail": message}
    try:
        return summary(topic_id, get_topic(topic_id))
    except HTTPException as e:
        if e.status_code != 409:
            raise
    return {"topicId": topic_id, "status": "processing", "stage": job["stage"], "percent": job["percent"]}


@app.post("/chat")
def chat(body: ChatIn):
    topic = get_topic(body.topicId)
    question = rag.clean_question(body.question)
    asked = rag.wants_diagram(body.question)
    # A diagram named in the question comes first. Otherwise look at the PDF's own figures.
    diagram = images.supplied_match(question, topic["images"], topic["image_vectors"])
    if diagram is None:
        diagram = images.caption_match(question, topic["images"], asked)
    result = rag.answer(question, topic["chunks"], topic["vectors"], diagram, topic["index"], asked)

    image = score = None  # a refusal never gets a picture
    if result["grounded"] and diagram:
        image = diagram
    elif result["grounded"]:
        image, score = images.pick_image(
            question, result["answer"], topic["images"], topic["image_vectors"], result["topic_chunks"], asked)

    if asked and result["grounded"] and image is None:
        result["answer"] += "\n\nThis PDF has no diagram for this topic."
    return {
        "answer": result["answer"],
        "image": with_url(body.topicId, image) if image else None,
        "sources": result["sources"],
        "debug": {"top_score": round(result["top_score"], 3), "reason": result["reason"],
                  "image_score": score},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    return [with_url(topic_id, i) for i in get_topic(topic_id)["images"]]


@app.get("/images/{topic_id}/{filename}")
def image_file(topic_id: str, filename: str):
    get_topic(topic_id)
    path = store.image_path(topic_id, filename)
    if path is None:
        raise HTTPException(404, "Image not found")
    return FileResponse(path)
