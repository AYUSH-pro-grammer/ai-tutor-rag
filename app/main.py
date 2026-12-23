"""HTTP API and web page."""

import os
import tempfile
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from . import config as C
from . import images, ingest, llm, rag, store

app = FastAPI(title="AI Tutor", description="Ask questions about a chapter PDF.")
app.mount("/static", StaticFiles(directory=C.STATIC_DIR), name="static")


@app.exception_handler(llm.ModelUnavailable)
def model_unavailable(_: Request, e: llm.ModelUnavailable):
    return JSONResponse({"detail": str(e)}, status_code=503)


@app.exception_handler(RequestValidationError)
def invalid_request(_: Request, e: RequestValidationError):
    problems = [f"{err['loc'][-1]}: {err['msg']}" for err in e.errors()]
    return JSONResponse({"detail": "; ".join(problems)}, status_code=422)


def get_topic(topic_id: str) -> store.Topic:
    try:
        return store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    except KeyError:
        raise HTTPException(404, "Unknown topicId. Upload a chapter PDF first.")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(C.STATIC_DIR / "index.html")


# Plain 'def' endpoints run in a thread pool, so a slow model call does not block other users.
@app.post("/upload")
def upload(file: Annotated[UploadFile, File()]):
    """Extract text, embed the chunks, save the index and return its topicId."""
    if (file.size or 0) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"The PDF is larger than {C.MAX_PDF_MB} MB.")
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted.")
    data = file.file.read()
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF.")

    topic_id = store.topic_id_for(data)
    try:
        topic = store.load(topic_id)
    except KeyError:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "upload.pdf")
            with open(path, "wb") as f:
                f.write(data)
            try:
                pages, chunks, vectors = ingest.build_index(path)
            except ValueError as e:
                raise HTTPException(422, str(e))
        items = images.load_images()
        chapter_images = images.images_for_chapter(items, images.embed_images(items), vectors)
        topic = store.Topic({"filename": file.filename, "pages": len(pages)}, chunks, vectors, *chapter_images)
        store.save(topic_id, topic)
    return {
        "topicId": topic_id,
        "filename": topic.meta["filename"],
        "pages": topic.meta["pages"],
        "chunks": len(topic.chunks),
        "images": len(topic.images),
    }


class ChatIn(BaseModel):
    topicId: str
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)]


@app.post("/chat")
def chat(body: ChatIn):
    """Retrieve chunks, generate a grounded answer and pick at most one diagram."""
    t = get_topic(body.topicId)
    r = rag.answer(body.question, t.chunks, t.vectors, t.images, t.image_vectors)
    return {
        "answer": r["answer"],
        "image": r["image"],
        "sources": r["sources"],
        "debug": {"top_score": round(r["top_score"], 3), "image_score": r["image_score"], "llm_called": r["llm_called"]},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    """Metadata of the diagrams that belong to this chapter."""
    return [images.with_url(i) for i in get_topic(topic_id).images]
