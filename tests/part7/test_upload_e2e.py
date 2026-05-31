from __future__ import annotations

from backend.knowledge.rag_pipeline import RankedChunk
from backend.tools import configure_tools
from backend.tools.search_papers import search_papers
from tests.part7.conftest import pdf_bytes


class FakePipeline:
    def search(self, **kwargs):
        return [
            RankedChunk(
                chunk_id="paper_one__abstract__0",
                paper_id="paper_one",
                section="abstract",
                text="[Paper One.pdf > abstract] scaled dot-product attention",
                score=0.9,
                page=1,
            )
        ]


def test_upload_then_search(client, api_runtime):
    client.post("/papers/upload", files={"file": ("Paper One.pdf", pdf_bytes(), "application/pdf")})
    configure_tools(rag_pipeline=FakePipeline())

    result = search_papers("attention", paper_id="paper_one")

    assert result["chunks"]
    assert result["chunks"][0]["paper_id"] == "paper_one"
