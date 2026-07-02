"""RAG chat endpoint with optional multi-turn conversation support."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import ChatMessage, ChatSession
from app.schemas import ChatRequest, ChatResponse, ChatSource
from app.services import embedding_service, retrieval_service
from app.services.ollama_service import OllamaError
from app.services.rag_service import compute_confidence, generate_answer

router = APIRouter(prefix="/chat", tags=["chat"])

_PREVIEW_LENGTH = 300


def _get_or_create_session(db: Session, conversation_id) -> ChatSession:
    if conversation_id is not None:
        session = db.get(ChatSession, conversation_id)
        if session is not None:
            return session
        # Unknown id: fall through and start a fresh session rather than 404,
        # so clients can pass a client-generated id on the very first turn.
    session = ChatSession()
    db.add(session)
    db.flush()
    return session


def _recent_history(db: Session, session: ChatSession) -> list[dict[str, str]]:
    """Return the last N messages of the session as Ollama chat messages,
    oldest first, to give the model short-term conversational context."""
    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session.id)
        .order_by(ChatMessage.created_at.desc())
        .limit(settings.CHAT_HISTORY_MESSAGES)
        .all()
    )
    messages.reverse()
    return [{"role": m.role, "content": m.content} for m in messages]


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    """Answer a question using Retrieval-Augmented Generation:
    1. Retrieve the top-k relevant chunks for the question.
    2. Build a grounded prompt (+ recent conversation history).
    3. Ask the local Ollama chat model to answer strictly from that context.
    4. Persist the turn and return the answer with sources and a confidence level.
    """
    session = _get_or_create_session(db, request.conversation_id)
    history = _recent_history(db, session)

    try:
        query_embedding = embedding_service.embed_text(request.question)
        retrieved = retrieval_service.search_similar_chunks(db, query_embedding, top_k=request.top_k)
        answer = generate_answer(request.question, retrieved, history=history)
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=f"Ollama unavailable: {exc}") from exc

    confidence = compute_confidence(retrieved)
    sources = [
        ChatSource(
            document_id=item.document.id,
            document_name=item.document.filename,
            chunk_index=item.chunk.chunk_index,
            similarity_score=round(item.similarity_score, 4),
            content_preview=item.chunk.content[:_PREVIEW_LENGTH],
        )
        for item in retrieved
    ]

    db.add(ChatMessage(session_id=session.id, role="user", content=request.question))
    db.add(
        ChatMessage(
            session_id=session.id,
            role="assistant",
            content=answer,
            sources=[s.model_dump(mode="json") for s in sources],
            confidence=confidence,
        )
    )
    db.commit()

    return ChatResponse(
        conversation_id=session.id,
        answer=answer,
        sources=sources,
        confidence=confidence,
    )
