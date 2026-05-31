from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.main import AppRuntime, create_app


def test_health_ready(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_loading_runtime_health_and_503():
    runtime = AppRuntime(ready=False, status="loading")
    app = create_app(testing=True, runtime=runtime)
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "loading"
        response = client.get("/papers")
        assert response.status_code == 503


def test_missing_api_key_startup_fails(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    app = create_app(testing=False)

    with pytest.raises(RuntimeError):
        with TestClient(app):
            pass
