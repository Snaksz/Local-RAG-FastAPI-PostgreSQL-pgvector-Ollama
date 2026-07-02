"""Thin client around the local Ollama HTTP API.

Ollama must be running locally (default http://localhost:11434) with the
required models pulled:

    ollama pull nomic-embed-text
    ollama pull llama3.1

No paid/external APIs are used anywhere in this project.
"""

import httpx

from app.config import settings


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or returns an unexpected response."""


def _client() -> httpx.Client:
    return httpx.Client(base_url=settings.OLLAMA_BASE_URL, timeout=settings.OLLAMA_TIMEOUT_SECONDS)


def get_embedding(text: str, model: str | None = None) -> list[float]:
    """Get a single embedding vector for `text` from Ollama."""
    model_name = model or settings.OLLAMA_EMBED_MODEL
    try:
        with _client() as client:
            response = client.post("/api/embeddings", json={"model": model_name, "prompt": text})
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPError as exc:
        raise OllamaError(f"Failed to reach Ollama for embeddings: {exc}") from exc

    embedding = data.get("embedding")
    if not embedding:
        raise OllamaError(f"Ollama returned no embedding for model '{model_name}': {data}")
    return embedding


def get_embeddings(texts: list[str], model: str | None = None) -> list[list[float]]:
    """Embed multiple texts. Ollama's /api/embeddings takes one prompt at a
    time, so we simply loop; this keeps the implementation simple and is
    fast enough for local document ingestion workloads."""
    return [get_embedding(text, model=model) for text in texts]


def chat_completion(messages: list[dict[str, str]], model: str | None = None) -> str:
    """Send a chat-style conversation to the local Ollama chat model and
    return the assistant's reply text (non-streaming)."""
    model_name = model or settings.OLLAMA_CHAT_MODEL
    try:
        with _client() as client:
            response = client.post(
                "/api/chat",
                json={"model": model_name, "messages": messages, "stream": False},
            )
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPError as exc:
        raise OllamaError(f"Failed to reach Ollama for chat completion: {exc}") from exc

    message = data.get("message", {})
    content = message.get("content")
    if not content:
        raise OllamaError(f"Ollama returned no content for model '{model_name}': {data}")
    return content


def is_reachable() -> bool:
    """Best-effort check used by the /health endpoint."""
    try:
        with httpx.Client(base_url=settings.OLLAMA_BASE_URL, timeout=3.0) as client:
            response = client.get("/api/tags")
            return response.status_code == 200
    except httpx.HTTPError:
        return False
