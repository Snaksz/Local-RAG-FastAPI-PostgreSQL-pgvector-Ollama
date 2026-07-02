"""Document ingestion pipeline: save file -> extract text -> chunk ->
embed -> persist. Also handles listing and deletion."""

import os
import uuid
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from app.config import settings
from app.models import Document, DocumentChunk
from app.services import embedding_service
from app.services.chunking_service import split_text
from app.utils.file_loader import UnsupportedFileTypeError, extract_text


class DocumentProcessingError(RuntimeError):
    """Raised when a document cannot be processed (extraction, embedding, etc.)."""


def _save_upload(filename: str, content: bytes) -> str:
    """Persist the raw uploaded file to disk under a unique name and return its path."""
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = f"{uuid.uuid4()}_{Path(filename).name}"
    file_path = upload_dir / safe_name
    file_path.write_bytes(content)
    return str(file_path)


def ingest_document(db: Session, filename: str, content: bytes) -> Document:
    """Full ingestion pipeline for one uploaded file.

    Raises DocumentProcessingError on any failure; a Document row with
    status="failed" is still persisted so the failure is visible via
    GET /documents.
    """
    file_ext = Path(filename).suffix.lower()
    if file_ext not in settings.ALLOWED_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file type '{file_ext}'. Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}"
        )

    file_path = _save_upload(filename, content)

    document = Document(
        filename=filename,
        file_type=file_ext.lstrip("."),
        file_path=file_path,
        status="processing",
    )
    db.add(document)
    db.flush()  # assign document.id without committing yet

    try:
        text = extract_text(file_path, file_ext)
        if not text.strip():
            raise DocumentProcessingError("No extractable text found in document.")

        chunks = split_text(text)
        if not chunks:
            raise DocumentProcessingError("Document produced zero chunks after splitting.")

        embeddings = embedding_service.embed_chunks(chunks)

        for index, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
            db.add(
                DocumentChunk(
                    document_id=document.id,
                    chunk_index=index,
                    content=chunk_text,
                    embedding=embedding,
                    meta={"source": filename},
                )
            )

        document.status = "completed"
        db.commit()
        db.refresh(document)
        return document

    except (UnsupportedFileTypeError, DocumentProcessingError) as exc:
        document.status = "failed"
        document.error_message = str(exc)
        db.commit()
        raise DocumentProcessingError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface any embedding/DB error as a failed doc
        document.status = "failed"
        document.error_message = f"Unexpected error: {exc}"
        db.commit()
        raise DocumentProcessingError(str(exc)) from exc


def list_documents(db: Session) -> list[Document]:
    return db.query(Document).order_by(Document.created_at.desc()).all()


def delete_document(db: Session, document_id: UUID) -> bool:
    document = db.get(Document, document_id)
    if document is None:
        return False

    # Chunks are removed via ON DELETE CASCADE / relationship cascade.
    if os.path.exists(document.file_path):
        os.remove(document.file_path)

    db.delete(document)
    db.commit()
    return True
