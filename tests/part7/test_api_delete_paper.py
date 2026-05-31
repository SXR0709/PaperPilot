from __future__ import annotations

from tests.part7.conftest import seed_paper


def test_delete_paper_cleans_file_and_indexes(client, api_runtime):
    path = seed_paper(api_runtime, "p1")

    response = client.delete("/papers/p1")

    assert response.status_code == 200
    assert not path.exists()
    assert api_runtime.bm25_index.get_paper("p1") is None
    assert api_runtime.chroma_store.get_by_metadata({"paper_id": "p1"})["ids"] == []


def test_delete_paper_not_found(client):
    response = client.delete("/papers/missing")

    assert response.status_code == 404
    assert response.json()["detail"]["error_code"] == "PAPER_NOT_FOUND"


def test_delete_processing_paper_conflict(client, api_runtime):
    seed_paper(api_runtime, "p1", status="processing")

    response = client.delete("/papers/p1")

    assert response.status_code == 409
    assert response.json()["detail"]["error_code"] == "STILL_INDEXING"
