import os
import shutil
import tempfile

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app import rag
from app.db import Base, SessionLocal, engine
from app.models import Conversation
from app.repositories import ConversationRepository

Base.metadata.create_all(engine)
app = FastAPI(title="DocMind AI")


def get_repo():
    with SessionLocal() as session:
        yield ConversationRepository(session)


class ChatRequest(BaseModel):
    question: str


@app.post("/conversations")
def create_conversation(repo: ConversationRepository = Depends(get_repo)):
    conv = repo.create("New chat")
    return {"id": conv.id}


@app.post("/conversations/{conversation_id}/chat")
def chat(conversation_id: int, body: ChatRequest, repo: ConversationRepository = Depends(get_repo)):
    if repo.session.get(Conversation, conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    history = repo.get_history(conversation_id, limit=6)
    result = rag.ask(body.question, history)
    repo.add_message(conversation_id, "user", body.question)
    repo.add_message(conversation_id, "assistant", result["answer"])
    return result


@app.post("/documents/upload")
def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        chunk_count = rag.process_pdf(tmp_path)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        os.unlink(tmp_path)

    return {"filename": file.filename, "chunks_indexed": chunk_count}

from app.streaming import router as streaming_router
app.include_router(streaming_router)
