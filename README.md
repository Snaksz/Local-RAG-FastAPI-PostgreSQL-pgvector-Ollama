# Local RAG: FastAPI + PostgreSQL/pgvector + Ollama

A complete, fully local Retrieval-Augmented Generation (RAG) application.
No paid APIs, no OpenAI — everything runs on your machine.

## What is RAG?

Large language models only know what was in their training data, and they
can confidently make things up ("hallucinate") when asked about documents
they've never seen. **Retrieval-Augmented Generation** fixes this by
giving the model relevant, up-to-date context at query time:

1. **Ingest**: your documents are split into small overlapping text
   *chunks*, and each chunk is converted into a numeric vector
   (*embedding*) that captures its meaning.
2. **Store**: chunks + embeddings are stored in PostgreSQL using the
   `pgvector` extension, which adds vector columns and similarity search
   directly to a normal relational database.
3. **Retrieve**: when you ask a question, the question itself is embedded,
   and pgvector finds the chunks whose vectors are most *similar* (cosine
   similarity) to the question's vector.
4. **Generate**: those chunks are inserted into a prompt sent to a local
   chat model, which is instructed to answer using *only* that context —
   and to say so plainly if the context isn't enough.

This project implements all four steps end-to-end using **Ollama** for
both embeddings (`nomic-embed-text`) and chat generation (`llama3.1` or
`mistral`), so no data ever leaves your machine and no API keys are
required.

## Project structure

```
rag-fastapi-postgres-ollama/
│
├── app/
│   ├── main.py                 # FastAPI app, /health, router wiring
│   ├── config.py                # Settings loaded from env vars / .env
│   ├── database.py              # SQLAlchemy engine/session
│   ├── models.py                # ORM models (documents, chunks, chat)
│   ├── schemas.py                # Pydantic request/response models
│   ├── api/
│   │   ├── documents.py          # POST /documents/upload, GET/DELETE
│   │   ├── search.py             # POST /search
│   │   └── chat.py               # POST /chat (RAG)
│   ├── services/
│   │   ├── ollama_service.py      # HTTP client for local Ollama API
│   │   ├── document_service.py     # Upload -> extract -> chunk -> embed -> store
│   │   ├── chunking_service.py      # Recursive character text splitter
│   │   ├── embedding_service.py      # Embedding helpers
│   │   ├── retrieval_service.py       # pgvector similarity search
│   │   └── rag_service.py             # Prompt building + confidence scoring
│   └── utils/
│       └── file_loader.py              # PDF / TXT / MD / DOCX text extraction
│
├── migrations/                  # Alembic migrations (pgvector-aware)
├── uploads/                      # Uploaded files are stored here
├── tests/                         # Pytest unit tests + sample data
├── docker-compose.yml               # PostgreSQL + pgvector
├── requirements.txt
├── .env.example
├── run.sh                             # One-shot: db up, migrate, serve
└── README.md
```

## Prerequisites

- Python 3.11+
- Docker (for PostgreSQL + pgvector) — or a local Postgres with pgvector installed
- [Ollama](https://ollama.com) installed and running locally

## 1. Install Ollama models

```bash
ollama pull nomic-embed-text
ollama pull llama3.1
# or, alternatively:
# ollama pull mistral
```

Make sure Ollama is running (it usually runs as a background service, or
start it manually):

```bash
ollama serve
```

It should be reachable at `http://localhost:11434`.

## 2. Set up the project

```bash
cd rag-fastapi-postgres-ollama
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env if you want to change model names, ports, chunk sizes, etc.
```

## 3. Start PostgreSQL (pgvector) and run migrations

```bash
docker compose up -d db
alembic upgrade head
```

The initial migration (`migrations/versions/0001_initial_schema.py`)
creates the `vector` extension and all four tables: `documents`,
`document_chunks`, `chat_sessions`, `chat_messages`.

## 4. Run the API

```bash
uvicorn app.main:app --reload
```

Or simply:

```bash
./run.sh
```

which starts Postgres via docker-compose, waits for it to be healthy, runs
migrations, checks Ollama connectivity, and launches the API on
`http://localhost:8000`.

Interactive API docs: `http://localhost:8000/docs`

## API reference & example curl commands

### Health check

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "database": true, "ollama": true, "detail": null}
```

### Upload a document

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@tests/data/sample.txt"
```

```json
{
  "id": "b3c1...",
  "filename": "sample.txt",
  "file_type": "txt",
  "status": "completed",
  "chunk_count": 1,
  "error_message": null,
  "created_at": "2026-07-01T12:00:00Z"
}
```

Supported types: `.pdf`, `.txt`, `.md`, `.docx` (docx requires `python-docx`,
already in requirements.txt).

### List documents

```bash
curl http://localhost:8000/documents
```

### Delete a document

```bash
curl -X DELETE http://localhost:8000/documents/<document_id>
```

Deletes the document row, its file on disk, and all associated chunks
(cascading delete).

### Semantic search

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What is retrieval-augmented generation?", "top_k": 5}'
```

```json
{
  "query": "What is retrieval-augmented generation?",
  "results": [
    {
      "document_id": "b3c1...",
      "document_name": "sample.txt",
      "chunk_index": 0,
      "content_preview": "Retrieval-Augmented Generation (RAG) is a technique...",
      "similarity_score": 0.8421
    }
  ]
}
```

### RAG chat

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How does this project store embeddings?"}'
```

```json
{
  "conversation_id": "a7f0...",
  "answer": "Embeddings are stored in PostgreSQL using the pgvector extension...",
  "sources": [
    {
      "document_id": "b3c1...",
      "document_name": "sample.txt",
      "chunk_index": 0,
      "similarity_score": 0.81,
      "content_preview": "This project implements a fully local RAG pipeline..."
    }
  ],
  "confidence": "High"
}
```

To continue the same conversation (so recent history is used as context),
pass the returned `conversation_id` on the next call:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "And what model generates the answer?", "conversation_id": "a7f0..."}'
```

If the documents don't contain enough information, the model is instructed
to say so explicitly, and `confidence` will be `"Low"`.

## How chunking works

`app/services/chunking_service.py` implements a **recursive character text
splitter**:

- It first tries to split on paragraph breaks (`\n\n`), then line breaks,
  then sentence boundaries (`. `), then spaces, then raw characters —
  falling back to a smaller separator only when a piece is still too big.
- Default target chunk size: **3000 characters** (~800 tokens).
- Default overlap between consecutive chunks: **500 characters** (~150
  tokens), so context isn't lost across chunk boundaries.
- Chunk order is always preserved via `chunk_index`.

Tune these via `CHUNK_SIZE` / `CHUNK_OVERLAP` in `.env`.

## How retrieval + confidence scoring work

- Chunks are ranked by pgvector **cosine distance** (`embedding <=> query`,
  via SQLAlchemy's `.cosine_distance()`); similarity = `1 - distance`.
- Top **5** chunks are retrieved by default (`TOP_K` in `.env`).
- Confidence is derived from the top match's similarity score:
  - **High**: top similarity ≥ `HIGH_CONFIDENCE_THRESHOLD` (default 0.75)
  - **Medium**: top similarity ≥ `MEDIUM_CONFIDENCE_THRESHOLD` (default 0.55)
  - **Low**: below that, or no chunks retrieved at all
- The system prompt explicitly instructs the model not to use outside
  knowledge and to say "the provided documents do not contain enough
  information" when the context is insufficient.

## Database schema

| Table              | Purpose                                                              |
|---------------------|-----------------------------------------------------------------------|
| `documents`          | One row per uploaded file (filename, type, status, path)              |
| `document_chunks`     | One row per chunk: `document_id`, `chunk_index`, `content`, `embedding` (vector(768)), `metadata` (JSONB) |
| `chat_sessions`        | One row per conversation                                              |
| `chat_messages`         | One row per user/assistant message, with `sources` (JSONB) and `confidence` |

## Running tests

```bash
pytest
```

Tests cover the chunking splitter, file text extraction, and a `/health`
smoke test. They don't require Postgres or Ollama to be running (the
health endpoint degrades gracefully instead of failing).

## Configuration reference (`.env`)

| Variable                    | Default                                              | Purpose                          |
|-------------------------------|--------------------------------------------------------|-------------------------------------|
| `DATABASE_URL`                  | `postgresql+psycopg://raguser:ragpassword@localhost:5432/ragdb` | SQLAlchemy connection string |
| `OLLAMA_BASE_URL`                 | `http://localhost:11434`                                  | Local Ollama server            |
| `OLLAMA_EMBED_MODEL`               | `nomic-embed-text`                                          | Embedding model                |
| `OLLAMA_CHAT_MODEL`                 | `llama3.1`                                                    | Chat/generation model          |
| `EMBED_DIM`                           | `768`                                                            | Must match embedding model output size |
| `CHUNK_SIZE` / `CHUNK_OVERLAP`          | `3000` / `500`                                                      | Chunking parameters (characters) |
| `TOP_K`                                   | `5`                                                                    | Chunks retrieved per query   |
| `HIGH_CONFIDENCE_THRESHOLD` / `MEDIUM_CONFIDENCE_THRESHOLD` | `0.75` / `0.55`                                | Confidence bucketing          |
| `CHAT_HISTORY_MESSAGES`                     | `6`                                                                      | Recent messages fed as context |
| `UPLOAD_DIR`                                   | `uploads`                                                                  | Where uploaded files are stored |

## Notes on production-readiness

- Schema changes are managed exclusively via Alembic migrations — the app
  never auto-creates tables at startup.
- All Ollama calls are isolated in `ollama_service.py`; swapping models or
  even swapping Ollama for another local inference server only requires
  changes there.
- Errors from Ollama (unreachable, model not pulled) surface as `503`
  responses; unsupported/empty files surface as `4xx` with a clear detail
  message; failed ingestions are still recorded as a `Document` row with
  `status="failed"` and an `error_message`, so nothing is silently lost.
