import logging
import os
import shutil
import time
import tempfile

import httpx
from google.genai import errors

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app import rag
from app.db import Base, SessionLocal, engine
from app.models import Conversation
from app.repositories import ConversationRepository
from app.security import rate_limit, require_api_key

Base.metadata.create_all(engine)
app = FastAPI(title="DocMind AI")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("docmind")


@app.middleware("http")
async def log_requests(request, call_next):
    """Log method, path, status and time. Never logs headers, bodies or query strings."""
    start = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code,
             (time.perf_counter() - start) * 1000)
    return response


def get_repo():
    with SessionLocal() as session:
        yield ConversationRepository(session)


class ChatRequest(BaseModel):
    question: str


@app.post("/conversations", dependencies=[Depends(rate_limit), Depends(require_api_key)])
def create_conversation(repo: ConversationRepository = Depends(get_repo)):
    conv = repo.create("New chat")
    return {"id": conv.id}


@app.post("/conversations/{conversation_id}/chat", dependencies=[Depends(rate_limit), Depends(require_api_key)])
def chat(conversation_id: int, body: ChatRequest, repo: ConversationRepository = Depends(get_repo)):
    if repo.session.get(Conversation, conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    history = repo.get_history(conversation_id, limit=6)
    try:
        result = rag.ask(body.question, history)
    except (errors.APIError, httpx.HTTPError):
        raise HTTPException(status_code=503, detail="Model temporarily unavailable, try again")
    repo.add_message(conversation_id, "user", body.question)
    repo.add_message(conversation_id, "assistant", result["answer"])
    return result


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(rag.chunks)}


@app.get("/documents", dependencies=[Depends(rate_limit), Depends(require_api_key)])
def list_documents():
    return {"documents": rag.doc_counts()}


@app.post("/documents/upload", dependencies=[Depends(rate_limit), Depends(require_api_key)])
def upload_document(file: UploadFile = File(...), name: str | None = None):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_name = rag.slugify(name or os.path.splitext(file.filename)[0])
    if not doc_name:
        raise HTTPException(status_code=422, detail="Could not derive a document name; pass ?name=...")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        chunk_count = rag.add_document(tmp_path, doc_name)
    except rag.DuplicateDocumentError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except (errors.APIError, httpx.HTTPError):
        raise HTTPException(status_code=503, detail="Embedding service unavailable, try again")
    finally:
        os.unlink(tmp_path)

    return {"filename": file.filename, "doc": doc_name, "chunks_indexed": chunk_count}

from app.streaming import router as streaming_router
app.include_router(streaming_router)
