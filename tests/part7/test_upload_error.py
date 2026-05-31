from __future__ import annotations

from tests.part7.conftest import pdf_bytes


def test_upload_index_failure_marks_failed(client, api_runtime):
    async def failing_indexer(paper_id, file_path, filename):
        raise RuntimeError("broken pdf")

    api_runtime.index_paper = failing_indexer

    response = client.post(
        "/papers/upload",
        files={"file": ("Broken.pdf", pdf_bytes("broken"), "application/pdf")},
    )

    assert response.status_code == 202
    paper = api_runtime.bm25_index.get_paper("broken")
    assert paper.status == "failed"
    assert "broken pdf" in paper.fail_reason
