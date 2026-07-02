"""Application configuration, loaded from environment variables / .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central place for all tunable settings. Every value can be overridden
    via environment variables or a local .env file (see .env.example)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Database -----------------------------------------------------
    DATABASE_URL: str = "postgresql+psycopg://raguser:ragpassword@localhost:5432/ragdb"

    # --- Ollama ---------------------------------------------------------
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_EMBED_MODEL: str = "nomic-embed-text"
    OLLAMA_CHAT_MODEL: str = "llama3.1"
    OLLAMA_TIMEOUT_SECONDS: float = 120.0

    # nomic-embed-text produces 768-dimensional embeddings. If you swap the
    # embedding model, update this to match its output dimension AND create
    # a new migration (pgvector column dimension is fixed at table creation).
    EMBED_DIM: int = 768

    # --- Chunking ---------------------------------------------------------
    CHUNK_SIZE: int = 3000  # characters, ~800 tokens
    CHUNK_OVERLAP: int = 500  # characters, ~150 tokens

    # --- Retrieval / RAG --------------------------------------------------
    TOP_K: int = 5
    HIGH_CONFIDENCE_THRESHOLD: float = 0.75
    MEDIUM_CONFIDENCE_THRESHOLD: float = 0.55
    CHAT_HISTORY_MESSAGES: int = 6  # number of recent messages to include as context

    # --- Storage ---------------------------------------------------------
    UPLOAD_DIR: str = "uploads"
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".md", ".docx")


@lru_cache
def get_settings() -> Settings:
    """Settings are cheap but immutable for the process lifetime; cache them."""
    return Settings()


settings = get_settings()
