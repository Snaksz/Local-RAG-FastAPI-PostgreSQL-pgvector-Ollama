"""Pydantic request/response models (API contracts)."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------
class DocumentResponse(BaseModel):
    id: uuid.UUID
    filename: str
    file_type: str
    status: str
    chunk_count: int
    error_message: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int


class DocumentDeleteResponse(BaseModel):
    id: uuid.UUID
    deleted: bool


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural-language search query")
    top_k: int | None = Field(default=None, ge=1, le=50)


class SearchResult(BaseModel):
    document_id: uuid.UUID
    document_name: str
    chunk_index: int
    content_preview: str
    similarity_score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


# --------------------------------------------------------------------------
# Chat / RAG
# --------------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    conversation_id: uuid.UUID | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)


class ChatSource(BaseModel):
    document_id: uuid.UUID
    document_name: str
    chunk_index: int
    similarity_score: float
    content_preview: str


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    answer: str
    sources: list[ChatSource]
    confidence: ConfidenceLevel


# --------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    ollama: bool
    detail: str | None = None
