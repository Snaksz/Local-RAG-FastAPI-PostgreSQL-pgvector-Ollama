"""Vector similarity search against PostgreSQL/pgvector."""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.config import settings
from app.models import Document, DocumentChunk


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    document: Document
    similarity_score: float  # 1 - cosine_distance, in [~-1, 1], higher is more similar


def search_similar_chunks(
    db: Session,
    query_embedding: list[float],
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Return the top-k document chunks most similar to `query_embedding`,
    ranked by pgvector cosine distance (smaller distance = more similar)."""
    k = top_k or settings.TOP_K

    # `cosine_distance` maps to pgvector's `<=>` operator. Cosine similarity
    # is then 1 - distance.
    distance = DocumentChunk.embedding.cosine_distance(query_embedding)
    stmt = (
        select(DocumentChunk, distance.label("distance"))
        .options(joinedload(DocumentChunk.document))
        .order_by(distance)
        .limit(k)
    )

    results = []
    for chunk, dist in db.execute(stmt).all():
        results.append(
            RetrievedChunk(
                chunk=chunk,
                document=chunk.document,
                similarity_score=1.0 - float(dist),
            )
        )
    return results


def get_document_by_id(db: Session, document_id: UUID) -> Document | None:
    return db.get(Document, document_id)
