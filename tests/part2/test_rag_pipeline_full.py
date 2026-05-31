"""Model-level RAG pipeline test with real BGE-M3 and BGE-Reranker."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import BGE_M3_MODEL_PATH, BGE_RERANKER_PATH
from backend.knowledge.embedder import Embedder, Reranker
from backend.knowledge.rag_pipeline import RAGPipeline
from backend.storage.bm25_index import BM25Index
from backend.storage.chroma_store import ChromaStore


def _require_model_path(path: str | Path, name: str) -> Path:
    model_path = Path(path)
    if not model_path.exists():
        pytest.skip(f"{name} not found at {model_path}")
    return model_path


@pytest.mark.model
def test_rag_pipeline_with_real_models_ranks_relevant_chunk(
    tmp_chroma_dir: Path, tmp_index_db: Path
):
    embedder = Embedder(_require_model_path(BGE_M3_MODEL_PATH, "BGE-M3"))
    reranker = Reranker(_require_model_path(BGE_RERANKER_PATH, "BGE-Reranker"))
    chroma = ChromaStore(str(tmp_chroma_dir), "test_rag_full")
    bm25 = BM25Index(tmp_index_db)

    docs = [
        "Scaled dot-product attention computes query-key similarity and applies softmax.",
        "The experiment reports accuracy and latency on benchmark datasets.",
        "Banana bread recipes usually include ripe bananas, flour, and cinnamon.",
    ]
    ids = ["paper1__method__0", "paper1__experiment__1", "paper2__misc__0"]
    metas = [
        {"paper_id": "paper1", "section": "method", "chunk_index": 0, "page": 1},
        {"paper_id": "paper1", "section": "experiment", "chunk_index": 1, "page": 2},
        {"paper_id": "paper2", "section": "misc", "chunk_index": 0, "page": 1},
    ]

    try:
        chroma.add_chunks(ids, docs, embedder.embed(docs), metas)
        bm25.add_chunks([(ids[i], metas[i]["paper_id"], docs[i]) for i in range(len(ids))])

        pipeline = RAGPipeline(chroma, bm25, embedder, reranker)
        results = pipeline.search("How does scaled dot-product attention work?", top_k=3)

        assert results
        assert results[0].chunk_id == "paper1__method__0"
    finally:
        bm25.close()
