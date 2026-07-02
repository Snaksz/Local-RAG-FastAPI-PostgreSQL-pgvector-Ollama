"""Smoke test for the /health endpoint. Works even without Postgres/Ollama
running locally, since /health degrades gracefully instead of raising."""

from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint_returns_200_regardless_of_backend_state():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in ("ok", "degraded")
    assert "database" in body
    assert "ollama" in body
