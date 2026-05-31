"""测试 RAG 检索管道（用 mock embedder/reranker）。"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from backend.knowledge.rag_pipeline import RAGPipeline, RankedChunk
from backend.storage.bm25_index import BM25Index
from backend.storage.chroma_store import ChromaStore


def _make_embedding(seed: float) -> list[float]:
    """生成简单的 10 维 embedding。"""
    return [seed * 0.1 + i * 0.01 for i in range(10)]


@pytest.fixture
def chroma(tmp_chroma_dir) -> ChromaStore:
    return ChromaStore(str(tmp_chroma_dir), "test_rag")


@pytest.fixture
def bm25(tmp_index_db) -> BM25Index:
    idx = BM25Index(tmp_index_db)
    yield idx
    idx.close()


@pytest.fixture
def mock_embedder():
    embedder = MagicMock()
    embedder.embed_query.return_value = _make_embedding(1.0)
    embedder.embed.side_effect = lambda texts: [_make_embedding(i) for i in range(len(texts))]
    return embedder


@pytest.fixture
def mock_reranker():
    reranker = MagicMock()

    def fake_rerank(query, passages, top_k=5):
        # 简单按原始顺序返回，分数递减
        results = [(i, 1.0 - i * 0.1) for i in range(min(len(passages), top_k))]
        return results

    reranker.rerank.side_effect = fake_rerank
    return reranker


def _seed_data(chroma: ChromaStore, bm25: BM25Index):
    """写入测试数据：2 篇论文各 3 个 chunk。"""
    all_ids = []
    all_docs = []
    all_embs = []
    all_metas = []

    for paper_idx, paper_id in enumerate(["paper1", "paper2"]):
        for i in range(3):
            sections = ["method", "method", "experiment"]
            cid = f"{paper_id}__{sections[i]}__{i}"
            doc = f"[{paper_id} > {sections[i]}] Content about topic {i} for {paper_id}"
            all_ids.append(cid)
            all_docs.append(doc)
            all_embs.append(_make_embedding(paper_idx * 3 + i))
            all_metas.append({
                "paper_id": paper_id,
                "section": sections[i],
                "chunk_index": i,
                "page": 1,
                "chunk_id": cid,
            })

    chroma.add_chunks(all_ids, all_docs, all_embs, all_metas)
    bm25.add_chunks([
        (all_ids[i], all_metas[i]["paper_id"], all_docs[i])
        for i in range(len(all_ids))
    ])


class TestRAGPipeline:
    def test_basic_search(self, chroma, bm25, mock_embedder, mock_reranker):
        _seed_data(chroma, bm25)
        pipeline = RAGPipeline(chroma, bm25, mock_embedder, mock_reranker)

        results = pipeline.search("topic")
        assert len(results) > 0
        assert all(isinstance(r, RankedChunk) for r in results)
        assert all(r.chunk_id for r in results)
        assert all(r.paper_id for r in results)

    def test_search_top_k(self, chroma, bm25, mock_embedder, mock_reranker):
        _seed_data(chroma, bm25)
        pipeline = RAGPipeline(chroma, bm25, mock_embedder, mock_reranker)

        results = pipeline.search("topic", top_k=2)
        assert len(results) <= 2

    def test_search_paper_id_filter(self, chroma, bm25, mock_embedder, mock_reranker):
        _seed_data(chroma, bm25)
        pipeline = RAGPipeline(chroma, bm25, mock_embedder, mock_reranker)

        results = pipeline.search("topic", paper_id="paper1")
        for r in results:
            assert r.paper_id == "paper1"

    def test_search_section_filter(self, chroma, bm25, mock_embedder, mock_reranker):
        _seed_data(chroma, bm25)
        pipeline = RAGPipeline(chroma, bm25, mock_embedder, mock_reranker)

        results = pipeline.search("topic", section="method")
        for r in results:
            assert r.section == "method"

    def test_search_empty_results(self, chroma, bm25, mock_embedder, mock_reranker):
        pipeline = RAGPipeline(chroma, bm25, mock_embedder, mock_reranker)
        results = pipeline.search("nonexistent query")
        assert results == []

    def test_rrf_fusion(self, chroma, bm25, mock_embedder, mock_reranker):
        """验证 RRF 融合去重。"""
        _seed_data(chroma, bm25)
        pipeline = RAGPipeline(chroma, bm25, mock_embedder, mock_reranker)

        # 直接测试 _rrf_fuse
        vector = [("c1", 0), ("c2", 1), ("c3", 2)]
        bm25_r = [("c2", 0), ("c3", 1), ("c4", 2)]
        fused = pipeline._rrf_fuse(vector, bm25_r)

        fused_ids = [cid for cid, _ in fused]
        # c2 在两路都有，应该得分最高
        assert "c2" in fused_ids
        # 所有 id 去重
        assert len(fused_ids) == len(set(fused_ids))
        assert len(fused_ids) == 4  # c1,c2,c3,c4

    def test_rrf_score_ordering(self, chroma, bm25, mock_embedder, mock_reranker):
        """两路都排第一的 chunk 应该 RRF 分最高。"""
        _seed_data(chroma, bm25)
        pipeline = RAGPipeline(chroma, bm25, mock_embedder, mock_reranker)

        vector = [("c1", 0), ("c2", 1)]
        bm25_r = [("c1", 0), ("c3", 1)]
        fused = pipeline._rrf_fuse(vector, bm25_r)

        # c1 两路都排第 0，RRF 分最高
        assert fused[0][0] == "c1"

    def test_result_has_text(self, chroma, bm25, mock_embedder, mock_reranker):
        _seed_data(chroma, bm25)
        pipeline = RAGPipeline(chroma, bm25, mock_embedder, mock_reranker)
        results = pipeline.search("topic")
        for r in results:
            assert len(r.text) > 0
            assert r.score > 0

    def test_search_can_run_bm25_only_without_embedder_or_reranker(self, chroma, bm25):
        _seed_data(chroma, bm25)
        pipeline = RAGPipeline(chroma, bm25, embedder=None, reranker=None)

        results = pipeline.search("topic 0", paper_id="paper1", top_k=2)

        assert results
        assert len(results) <= 2
        assert all(r.paper_id == "paper1" for r in results)


class TestBuildWhere:
    def test_no_filter(self):
        assert RAGPipeline._build_where(None, None) is None

    def test_paper_only(self):
        w = RAGPipeline._build_where("p1", None)
        assert w == {"paper_id": {"$eq": "p1"}}

    def test_section_only(self):
        w = RAGPipeline._build_where(None, "method")
        assert w == {"section": {"$eq": "method"}}

    def test_both(self):
        w = RAGPipeline._build_where("p1", "method")
        assert "$and" in w
        assert len(w["$and"]) == 2
