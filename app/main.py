"""The front desk: receives requests, checks them, calls the other files, returns JSON."""
from typing import Annotated

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from . import chunker, config as C, extract, figures, images, rag, store

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory=C.STATIC_DIR), name="static")


class ChatIn(BaseModel):
    topicId: str
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)]


@app.exception_handler(httpx.HTTPError)
async def model_error(request, exc):
    """Any Ollama problem becomes a clear 503 instead of a crash."""
    if isinstance(exc, httpx.TimeoutException):
        message = "The AI model took too long to reply. Please try again."
    elif isinstance(exc, httpx.HTTPStatusError):
        message = f"Ollama returned an error. Are {C.CHAT_MODEL} and {C.EMBED_MODEL} both pulled?"
    else:
        message = "The AI model isn't running. Start Ollama and try again."
    return JSONResponse(status_code=503, content={"detail": message})


def get_topic(topic_id: str) -> dict:
    try:
        topic = store.load(topic_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if topic is None:
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return topic


def with_url(topic_id: str, image: dict) -> dict:
    folder = "/static/images" if image.get("supplied") else f"/images/{topic_id}"
    return {**image, "url": f"{folder}/{image['filename']}"}


@app.get("/")
def home():
    return FileResponse(C.STATIC_DIR / "index.html")


# Plain 'def' (not 'async def'): FastAPI runs it in a thread, so a slow upload
# does not freeze the server for everyone else.
@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    limit = C.MAX_PDF_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"PDF is larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):  # a renamed .txt fails here
        raise HTTPException(400, "File is not a real PDF")

    topic_id = store.make_topic_id(data)
    topic = store.load(topic_id)
    if topic is None:
        try:
            pages = extract.extract_pages(data)
        except ValueError as e:
            raise HTTPException(422, str(e))
        chunks = chunker.chunk_pages(pages)
        if not chunks:
            raise HTTPException(422, "No usable text found")
        chapter = " ".join(p["text"].replace("\n", " ") for p in pages)
        found = figures.extract_figures(data, pages) + images.supplied_images(chapter)
        store.save(topic_id, pages[-1]["page"], chunks, rag.embed_chunks(chunks),
                   found, images.embed_images(found))
        topic = store.load(topic_id)
    return {"topicId": topic_id, "pages": topic["pages"], "chunks": len(topic["chunks"]),
            "images": len(topic["images"])}


@app.post("/chat")
def chat(body: ChatIn):
    topic = get_topic(body.topicId)
    question = rag.clean_question(body.question)
    # A diagram named in the question comes first. Otherwise look at the PDF's own figures.
    diagram = images.supplied_match(question, topic["images"], topic["image_vectors"])
    result = rag.answer(question, topic["chunks"], topic["vectors"], diagram)

    image = score = None  # a refusal never gets a picture
    if result["grounded"] and diagram:
        image = diagram
    elif result["grounded"]:
        image, score = images.pick_image(
            question, result["answer"], topic["images"], topic["image_vectors"], result["topic_chunks"])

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
