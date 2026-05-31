"""测试 papers 表 CRUD。"""

import pytest

from backend.storage.bm25_index import BM25Index, PaperRecord


@pytest.fixture
def db(tmp_index_db) -> BM25Index:
    idx = BM25Index(tmp_index_db)
    yield idx
    idx.close()


def _paper(paper_id: str = "p1", file_hash: str = "abc123") -> PaperRecord:
    return PaperRecord(
        paper_id=paper_id,
        filename="Test Paper.pdf",
        file_path="./papers/Test Paper.pdf",
        file_hash=file_hash,
        size_kb=1024,
        upload_time="2026-05-30T10:00:00",
        status="processing",
    )


class TestPapersCRUD:
    def test_insert_and_get(self, db: BM25Index):
        db.insert_paper(_paper())
        p = db.get_paper("p1")
        assert p is not None
        assert p.filename == "Test Paper.pdf"
        assert p.status == "processing"

    def test_get_nonexistent(self, db: BM25Index):
        assert db.get_paper("nonexistent") is None

    def test_list_papers(self, db: BM25Index):
        db.insert_paper(_paper("p1", "hash1"))
        db.insert_paper(
            PaperRecord(
                paper_id="p2",
                filename="Paper2.pdf",
                file_path="./papers/sub/Paper2.pdf",
                file_hash="hash2",
                size_kb=512,
                upload_time="2026-05-31T10:00:00",
                status="ready",
            )
        )
        papers = db.list_papers()
        assert len(papers) == 2

    def test_list_papers_sort_upload_time_desc(self, db: BM25Index):
        db.insert_paper(
            PaperRecord("p1", "A.pdf", "./A.pdf", "h1", 100, "2026-05-01T00:00:00", "ready")
        )
        db.insert_paper(
            PaperRecord("p2", "B.pdf", "./B.pdf", "h2", 100, "2026-05-02T00:00:00", "ready")
        )
        papers = db.list_papers(sort_by="upload_time_desc")
        assert papers[0].paper_id == "p2"

    def test_list_papers_sort_filename_asc(self, db: BM25Index):
        db.insert_paper(
            PaperRecord("p1", "Banana.pdf", "./B.pdf", "h1", 100, "2026-05-01T00:00:00", "ready")
        )
        db.insert_paper(
            PaperRecord("p2", "Apple.pdf", "./A.pdf", "h2", 100, "2026-05-02T00:00:00", "ready")
        )
        papers = db.list_papers(sort_by="filename_asc")
        assert papers[0].filename == "Apple.pdf"

    def test_list_papers_path_filter(self, db: BM25Index):
        db.insert_paper(
            PaperRecord("p1", "A.pdf", "./papers/RAG/A.pdf", "h1", 100, "2026-05-01T00:00:00", "ready")
        )
        db.insert_paper(
            PaperRecord("p2", "B.pdf", "./papers/CV/B.pdf", "h2", 100, "2026-05-01T00:00:00", "ready")
        )
        papers = db.list_papers(path="./papers/RAG/")
        assert len(papers) == 1
        assert papers[0].paper_id == "p1"

    def test_update_status(self, db: BM25Index):
        db.insert_paper(_paper())
        db.update_paper_status("p1", "ready")
        p = db.get_paper("p1")
        assert p.status == "ready"
        assert p.fail_reason is None

    def test_update_status_with_reason(self, db: BM25Index):
        db.insert_paper(_paper())
        db.update_paper_status("p1", "failed", "解析超时")
        p = db.get_paper("p1")
        assert p.status == "failed"
        assert p.fail_reason == "解析超时"

    def test_update_path(self, db: BM25Index):
        db.insert_paper(_paper())
        db.update_paper_path("p1", "./papers/new/Test Paper.pdf")
        p = db.get_paper("p1")
        assert p.file_path == "./papers/new/Test Paper.pdf"

    def test_delete_paper(self, db: BM25Index):
        db.insert_paper(_paper())
        db.delete_paper("p1")
        assert db.get_paper("p1") is None
        assert db.list_papers() == []

    def test_hash_unique_constraint(self, db: BM25Index):
        db.insert_paper(_paper("p1", "samehash"))
        with pytest.raises(Exception):
            db.insert_paper(_paper("p2", "samehash"))

    def test_check_hash_exists(self, db: BM25Index):
        db.insert_paper(_paper("p1", "unique_hash"))
        assert db.check_hash_exists("unique_hash") == "p1"
        assert db.check_hash_exists("nonexistent") is None
