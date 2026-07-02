"""Embedding generation, wrapping the Ollama embeddings API."""

from app.services import ollama_service


def embed_text(text: str) -> list[float]:
    """Embed a single piece of text (e.g. a search query)."""
    return ollama_service.get_embedding(text)


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """Embed a list of document chunks, preserving order."""
    return ollama_service.get_embeddings(chunks)
