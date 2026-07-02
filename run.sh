#!/usr/bin/env bash
# Convenience script: start Postgres, run migrations, launch the API.
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f .env ]; then
  echo "No .env found, copying .env.example -> .env"
  cp .env.example .env
fi

echo "Starting PostgreSQL (pgvector) via docker-compose..."
docker compose up -d db

echo "Waiting for PostgreSQL to become healthy..."
until [ "$(docker inspect -f '{{.State.Health.Status}}' rag_postgres 2>/dev/null)" = "healthy" ]; do
  sleep 1
done

echo "Applying database migrations..."
alembic upgrade head

echo "Checking Ollama connectivity..."
if ! curl -s -o /dev/null -w "" "${OLLAMA_BASE_URL:-http://localhost:11434}/api/tags"; then
  echo "WARNING: Ollama does not appear to be running at ${OLLAMA_BASE_URL:-http://localhost:11434}."
  echo "Start it with 'ollama serve' and pull the required models (see README)."
fi

echo "Starting FastAPI app on http://localhost:8000 ..."
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
