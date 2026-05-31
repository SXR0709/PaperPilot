"""测试 BM25 索引 + 启动重建。

BM25 在极小语料（<5 文档）下 IDF 可能为 0，测试用 5+ 文档保证区分度。
"""

import pytest

from backend.storage.bm25_index import BM25Index


@pytest.fixture
def bm25(tmp_index_db) -> BM25Index:
    idx = BM25Index(tmp_index_db)
    yield idx
    idx.close()


def _seed_corpus(bm25: BM25Index) -> None:
    """写入 6 个 chunk 作为基础语料，保证 BM25 IDF 有区分度。"""
    bm25.add_chunks([
        ("p1__method__0", "p1", "[Paper1 > Method] Transformer 使用 self-attention 机制进行序列建模"),
        ("p1__method__1", "p1", "[Paper1 > Method] 多头注意力 multi-head attention 并行计算"),
        ("p1__experiment__0", "p1", "[Paper1 > Experiment] BLEU 分数提升了 2 个点 实验结果"),
        ("p2__method__0", "p2", "[Paper2 > Method] RAG retrieval augmented generation 检索增强"),
        ("p2__method__1", "p2", "[Paper2 > Method] GraphRAG graph-based retrieval 图结构检索"),
        ("p2__experiment__0", "p2", "[Paper2 > Experiment] 检索召回率在大规模数据集上的表现"),
    ])


class TestBM25Search:
    def test_add_and_search_chinese(self, bm25: BM25Index):
        _seed_corpus(bm25)
        results = bm25.search("attention 机制")
        assert len(results) > 0
        chunk_ids = [r[0] for r in results]
        assert "p1__method__0" in chunk_ids

    def test_search_english(self, bm25: BM25Index):
        _seed_corpus(bm25)
        results = bm25.search("self-attention")
        assert len(results) > 0
        assert results[0][0].startswith("p1__")

    def test_search_empty_index(self, bm25: BM25Index):
        results = bm25.search("anything")
        assert results == []

    def test_search_with_paper_id_filter(self, bm25: BM25Index):
        _seed_corpus(bm25)
        results = bm25.search("attention", paper_id="p1")
        assert len(results) > 0
        assert all(r[0].startswith("p1__") for r in results)

    def test_search_with_section_filter(self, bm25: BM25Index):
        _seed_corpus(bm25)
        results = bm25.search("attention", section="method")
        assert len(results) > 0
        assert all("__method__" in r[0] for r in results)

    def test_delete_and_search(self, bm25: BM25Index):
        _seed_corpus(bm25)
        results_before = bm25.search("retrieval")
        assert len(results_before) > 0

        bm25.delete_chunks_by_paper("p2")
        results_after = bm25.search("retrieval")
        for r in results_after:
            assert not r[0].startswith("p2__")

    def test_top_k(self, bm25: BM25Index):
        chunks = [
            (f"p1__method__{i}", "p1", f"attention mechanism variant {i} 不同的描述内容 doc{i}")
            for i in range(10)
        ]
        bm25.add_chunks(chunks)
        results = bm25.search("attention", top_k=3)
        assert len(results) <= 3

    def test_rebuild_from_sqlite(self, bm25: BM25Index):
        _seed_corpus(bm25)

        bm25._bm25 = None
        bm25._chunk_ids = []
        bm25._tokenized_corpus = []
        assert bm25.search("Transformer") == []

        bm25.rebuild_memory_index()
        results = bm25.search("Transformer")
        assert len(results) > 0
        assert results[0][0] == "p1__method__0"

    def test_load_all_chunks(self, bm25: BM25Index):
        bm25.add_chunks([
            ("p1__method__0", "p1", "text1"),
            ("p1__method__1", "p1", "text2"),
        ])
        all_chunks = bm25.load_all_chunks()
        assert len(all_chunks) == 2
        ids = [c[0] for c in all_chunks]
        assert "p1__method__0" in ids

    def test_tokenize_filters_whitespace(self, bm25: BM25Index):
        tokens = BM25Index._tokenize("hello world  test")
        assert " " not in tokens
        assert "" not in tokens
        assert all(t == t.lower() for t in tokens)
