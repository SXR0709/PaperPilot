from __future__ import annotations

from tests.part7.conftest import pdf_bytes


def test_upload_pdf_returns_accepted_and_list_contains_paper(client):
    response = client.post(
        "/papers/upload",
        files={"file": ("Paper One.pdf", pdf_bytes(), "application/pdf")},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["paper_id"] == "paper_one"
    papers = client.get("/papers").json()["papers"]
    assert papers[0]["paper_id"] == "paper_one"
    assert papers[0]["status"] in {"processing", "ready"}


def test_upload_duplicate_hash_returns_409(client):
    payload = pdf_bytes("same")
    client.post("/papers/upload", files={"file": ("A.pdf", payload, "application/pdf")})

    response = client.post("/papers/upload", files={"file": ("B.pdf", payload, "application/pdf")})

    assert response.status_code == 409
    assert response.json()["detail"]["error_code"] == "DUPLICATE"


def test_upload_non_pdf_returns_400(client):
    response = client.post(
        "/papers/upload",
        files={"file": ("note.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["error_code"] == "NOT_PDF"


def test_upload_too_large_returns_413(client, monkeypatch):
    monkeypatch.setattr("backend.api.papers.MAX_PDF_SIZE_MB", 0)

    response = client.post(
        "/papers/upload",
        files={"file": ("big.pdf", b"abc", "application/pdf")},
    )

    assert response.status_code == 413
    assert response.json()["detail"]["error_code"] == "PDF_TOO_LARGE"
