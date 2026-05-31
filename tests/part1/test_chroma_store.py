"""测试 ChromaDB 存储层。"""

import pytest

from backend.storage.chroma_store import ChromaStore


@pytest.fixture
def store(tmp_chroma_dir) -> ChromaStore:
    return ChromaStore(persist_dir=str(tmp_chroma_dir), collection_name="test_papers")


def _make_chunks(paper_id: str, n: int = 3):
    ids = [f"{paper_id}__method__{i}" for i in range(n)]
    docs = [f"[{paper_id} > method] chunk content {i}" for i in range(n)]
    embeddings = [[float(i) * 0.1] * 10 for i in range(n)]
    metadatas = [
        {
            "paper_id": paper_id,
            "section": "method",
            "chunk_index": i,
            "page": 1,
            "chunk_id": ids[i],
        }
        for i in range(n)
    ]
    return ids, docs, embeddings, metadatas


class TestChromaStore:
    def test_add_and_count(self, store: ChromaStore):
        ids, docs, embs, metas = _make_chunks("paper1")
        store.add_chunks(ids, docs, embs, metas)
        assert store.count() == 3

    def test_get_by_ids(self, store: ChromaStore):
        ids, docs, embs, metas = _make_chunks("paper1")
        store.add_chunks(ids, docs, embs, metas)

        result = store.get_by_ids(["paper1__method__0", "paper1__method__2"])
        assert len(result["ids"]) == 2
        assert "chunk content 0" in result["documents"][0]

    def test_get_by_ids_partial_missing(self, store: ChromaStore):
        ids, docs, embs, metas = _make_chunks("paper1")
        store.add_chunks(ids, docs, embs, metas)

        result = store.get_by_ids(["paper1__method__0", "nonexistent__id"])
        assert len(result["ids"]) == 1

    def test_get_by_metadata(self, store: ChromaStore):
        ids1, docs1, embs1, metas1 = _make_chunks("paper1", 2)
        ids2, docs2, embs2, metas2 = _make_chunks("paper2", 2)
        store.add_chunks(ids1 + ids2, docs1 + docs2, embs1 + embs2, metas1 + metas2)

        result = store.get_by_metadata({"paper_id": "paper1"})
        assert len(result["ids"]) == 2
        for meta in result["metadatas"]:
            assert meta["paper_id"] == "paper1"

    def test_delete_by_paper_id(self, store: ChromaStore):
        ids1, docs1, embs1, metas1 = _make_chunks("paper1", 2)
        ids2, docs2, embs2, metas2 = _make_chunks("paper2", 2)
        store.add_chunks(ids1 + ids2, docs1 + docs2, embs1 + embs2, metas1 + metas2)
        assert store.count() == 4

        store.delete_by_paper_id("paper1")
        assert store.count() == 2

        result = store.get_by_metadata({"paper_id": "paper1"})
        assert len(result["ids"]) == 0

    def test_query_by_vector(self, store: ChromaStore):
        ids, docs, embs, metas = _make_chunks("paper1", 5)
        store.add_chunks(ids, docs, embs, metas)

        result = store.query_by_vector(embedding=[0.1] * 10, top_k=3)
        assert len(result["ids"][0]) <= 3

    def test_query_with_filter(self, store: ChromaStore):
        ids1, docs1, embs1, metas1 = _make_chunks("paper1", 3)
        # paper2 有不同 section
        ids2 = ["paper2__experiment__0"]
        docs2 = ["[paper2 > experiment] result"]
        embs2 = [[0.5] * 10]
        metas2 = [{"paper_id": "paper2", "section": "experiment", "chunk_index": 0, "page": 3, "chunk_id": ids2[0]}]
        store.add_chunks(ids1 + ids2, docs1 + docs2, embs1 + embs2, metas1 + metas2)

        result = store.query_by_vector(
            embedding=[0.1] * 10, top_k=10, where={"paper_id": "paper1"}
        )
        returned_ids = result["ids"][0]
        for rid in returned_ids:
            assert rid.startswith("paper1__")

    def test_update_metadata(self, store: ChromaStore):
        ids, docs, embs, metas = _make_chunks("paper1", 1)
        store.add_chunks(ids, docs, embs, metas)

        store.update_metadata(
            ["paper1__method__0"],
            [{"paper_id": "paper1", "section": "method", "chunk_index": 0, "page": 1, "chunk_id": "paper1__method__0", "file_path": "./new/path.pdf"}],
        )

        result = store.get_by_ids(["paper1__method__0"])
        assert result["metadatas"][0]["file_path"] == "./new/path.pdf"

    def test_empty_collection(self, store: ChromaStore):
        assert store.count() == 0
        result = store.get_by_ids(["nonexistent"])
        assert len(result["ids"]) == 0
