import json
import random
import time

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
import httpx
from google.genai import errors
from pydantic import BaseModel

from app import rag
from app.db import SessionLocal
from app.models import Conversation
from app.repositories import ConversationRepository
from app.security import rate_limit, require_api_key

router = APIRouter(dependencies=[Depends(rate_limit), Depends(require_api_key)])


def get_repo():
    with SessionLocal() as session:
        yield ConversationRepository(session)


class ChatRequest(BaseModel):
    question: str


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def generate_stream(prompt: str):
    """Yield text pieces. Falls back to the next model only if nothing was sent yet."""
    last_err = None
    for model in rag.MODELS:
        for attempt in range(2):
            started = False
            try:
                for piece in rag.client.models.generate_content_stream(model=model, contents=prompt):
                    if piece.text:
                        started = True
                        yield piece.text
                return
            except errors.APIError as e:
                if started:
                    raise
                last_err = e
                if e.code not in (429, 500, 503):
                    raise
                time.sleep(2 ** attempt * 2 + random.random())
    raise last_err


@router.post("/conversations/{conversation_id}/chat/stream")
def chat_stream(conversation_id: int, body: ChatRequest,
                repo: ConversationRepository = Depends(get_repo)):
    if repo.session.get(Conversation, conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    history = repo.get_history(conversation_id, limit=6)
    try:
        standalone = rag.condense_question(body.question, history)
        result = rag.retrieve(standalone, k=3)
    except (errors.APIError, httpx.HTTPError):
        raise HTTPException(status_code=503, detail="Model temporarily unavailable, try again")
    retrieved = result["chunks"]
    answerable = result["answerable"]
    prompt = rag.build_prompt(standalone, retrieved)

    def event_stream():
        parts = []
        try:
            yield sse("meta", {"standalone_question": standalone, "pages": []})
            if answerable:
                for piece in generate_stream(prompt):
                    parts.append(piece)
                    yield sse("token", {"text": piece})
            else:
                parts.append(rag.NOT_FOUND)
                yield sse("token", {"text": rag.NOT_FOUND})
        except Exception:
            yield sse("error", {"detail": "The model is busy. Please try again."})
            return
        # Own session: the request-scoped one may be closed by the time streaming ends.
        with SessionLocal() as s:
            r = ConversationRepository(s)
            r.add_message(conversation_id, "user", body.question)
            r.add_message(conversation_id, "assistant", "".join(parts))
        answer = "".join(parts)
        refused = (not answerable) or rag.is_refusal(answer)
        final_pages = [] if refused else sorted({r["chunk"]["page_number"] for r in retrieved})
        final_sources = [] if refused else rag.unique_sources(retrieved)
        yield sse("done", {"pages": final_pages, "sources": final_sources})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


