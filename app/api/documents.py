"""Document upload, listing, and deletion endpoints."""

import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import DocumentDeleteResponse, DocumentListResponse, DocumentResponse
from app.services import document_service
from app.services.ollama_service import OllamaError

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)) -> DocumentResponse:
    """Upload a PDF, TXT, or Markdown file. The file is text-extracted,
    chunked, embedded via Ollama, and stored with its embeddings in
    PostgreSQL/pgvector."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    content = file.file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        document = document_service.ingest_document(db, file.filename, content)
    except document_service.DocumentProcessingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=f"Ollama unavailable: {exc}") from exc

    return DocumentResponse.model_validate(document)


@router.get("", response_model=DocumentListResponse)
def list_documents(db: Session = Depends(get_db)) -> DocumentListResponse:
    """List all uploaded documents with their processing status and chunk counts."""
    documents = document_service.list_documents(db)
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(d) for d in documents],
        total=len(documents),
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(document_id: uuid.UUID, db: Session = Depends(get_db)) -> DocumentDeleteResponse:
    """Delete a document and all of its associated chunks."""
    deleted = document_service.delete_document(db, document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found.")
    return DocumentDeleteResponse(id=document_id, deleted=True)
