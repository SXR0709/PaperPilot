from __future__ import annotations

from tests.part7.conftest import seed_paper


def test_preview_returns_png(client, api_runtime):
    seed_paper(api_runtime, "p1")

    response = client.get("/papers/p1/preview?page=1")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG")


def test_preview_paper_not_found(client):
    response = client.get("/papers/missing/preview")

    assert response.status_code == 404


def test_preview_invalid_page(client, api_runtime):
    seed_paper(api_runtime, "p1")

    response = client.get("/papers/p1/preview?page=0")

    assert response.status_code == 400
    assert response.json()["detail"]["error_code"] == "INVALID_PAGE"
