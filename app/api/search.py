"""Semantic search endpoint (no LLM generation, just retrieval)."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import SearchRequest, SearchResponse, SearchResult
from app.services import embedding_service, retrieval_service
from app.services.ollama_service import OllamaError

router = APIRouter(prefix="/search", tags=["search"])

_PREVIEW_LENGTH = 300


@router.post("", response_model=SearchResponse)
def search(request: SearchRequest, db: Session = Depends(get_db)) -> SearchResponse:
    """Embed the query and return the top-k most similar document chunks."""
    try:
        query_embedding = embedding_service.embed_text(request.query)
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=f"Ollama unavailable: {exc}") from exc

    retrieved = retrieval_service.search_similar_chunks(db, query_embedding, top_k=request.top_k)

    results = [
        SearchResult(
            document_id=item.document.id,
            document_name=item.document.filename,
            chunk_index=item.chunk.chunk_index,
            content_preview=item.chunk.content[:_PREVIEW_LENGTH],
            similarity_score=round(item.similarity_score, 4),
        )
        for item in retrieved
    ]
    return SearchResponse(query=request.query, results=results)
