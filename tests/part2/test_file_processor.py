"""测试文件处理工具函数和 process_paper 编排。"""

import tempfile
from pathlib import Path

import pytest

from backend.knowledge.file_processor import (
    compute_file_hash,
    generate_paper_id,
    process_paper,
)
import backend.knowledge.file_processor as file_processor_module
from backend.knowledge.marker_parser import ParseResult
from backend.storage.bm25_index import BM25Index
from backend.storage.chroma_store import ChromaStore


def _write_tiny_pdf(path: Path) -> None:
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Tiny Process Paper", fontsize=18)
    page.insert_text((72, 120), "Abstract", fontsize=14)
    page.insert_text((72, 145), "This paper discusses transformer attention.", fontsize=11)
    page.insert_text((72, 190), "Methods", fontsize=14)
    page.insert_text((72, 215), "The method uses scaled dot-product attention.", fontsize=11)
    doc.save(path)
    doc.close()


class FakeEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(i + j) for j in range(10)] for i, _ in enumerate(texts)]


class TestComputeFileHash:
    def test_same_content_same_hash(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"test content")
            path1 = f.name
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"test content")
            path2 = f.name
        assert compute_file_hash(path1) == compute_file_hash(path2)
        Path(path1).unlink()
        Path(path2).unlink()

    def test_different_content_different_hash(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"content A")
            path1 = f.name
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"content B")
            path2 = f.name
        assert compute_file_hash(path1) != compute_file_hash(path2)
        Path(path1).unlink()
        Path(path2).unlink()

    def test_hash_is_sha256(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"data")
            path = f.name
        h = compute_file_hash(path)
        assert len(h) == 64  # SHA256 hex length
        Path(path).unlink()


class TestGeneratePaperId:
    def test_basic(self):
        pid = generate_paper_id("Attention is All You Need.pdf")
        assert pid == "attention_is_all_you_need"

    def test_no_extension(self):
        pid = generate_paper_id("My Paper.pdf")
        assert pid == "my_paper"

    def test_special_chars_removed(self):
        pid = generate_paper_id("Paper (v2) [final].pdf")
        assert "(" not in pid
        assert "[" not in pid

    def test_conflict_resolution(self):
        existing = {"attention_is_all_you_need"}
        pid = generate_paper_id("Attention is All You Need.pdf", existing)
        assert pid == "attention_is_all_you_need_2"

    def test_multiple_conflicts(self):
        existing = {"my_paper", "my_paper_2", "my_paper_3"}
        pid = generate_paper_id("My Paper.pdf", existing)
        assert pid == "my_paper_4"

    def test_no_conflict(self):
        existing = {"other_paper"}
        pid = generate_paper_id("My Paper.pdf", existing)
        assert pid == "my_paper"

    def test_dot_prefix_filename(self):
        pid = generate_paper_id(".pdf")
        # Path(".pdf").stem = ".pdf", 过滤非字母数字后 = "pdf"
        assert pid == "pdf"

    def test_truly_empty_stem(self):
        pid = generate_paper_id("!!!.pdf")
        # stem = "!!!", 过滤后为空 → fallback "paper"
        assert pid == "paper"


class TestProcessPaper:
    def test_process_paper_writes_chroma_and_bm25(
        self, tmp_path: Path, tmp_chroma_dir: Path, tmp_index_db: Path, monkeypatch
    ):
        pdf_path = tmp_path / "tiny_process_paper.pdf"
        _write_tiny_pdf(pdf_path)

        abstract = " ".join(
            ["This paper studies long-tailed visual recognition and robust evaluation."] * 8
        )
        method = " ".join(
            ["The method uses scaled dot-product attention for transformer retrieval."] * 8
        )
        markdown = (
            "# Tiny Process Paper\n\n"
            "## Abstract\n\n"
            f"{abstract}\n\n"
            "## Methods\n\n"
            f"{method}"
        )
        monkeypatch.setattr(
            "backend.knowledge.file_processor.parse_pdf",
            lambda _: ParseResult(
                markdown=markdown,
                metadata={"page_count": 1, "header_count": 3},
                headers=[
                    {"level": 1, "title": "Tiny Process Paper", "line": 1},
                    {"level": 2, "title": "Abstract", "line": 3},
                    {"level": 2, "title": "Methods", "line": 7},
                ],
            ),
        )

        chroma = ChromaStore(str(tmp_chroma_dir), "test_process_paper")
        bm25 = BM25Index(tmp_index_db)
        try:
            chunks = process_paper(
                file_path=pdf_path,
                paper_id="tiny_process_paper",
                paper_title="Tiny Process Paper",
                chroma_store=chroma,
                bm25_index=bm25,
                embedder=FakeEmbedder(),
            )

            assert chunks
            assert chroma.count() == len(chunks)
            assert bm25.search("scaled dot-product attention", top_k=1)
            stored = chroma.get_by_metadata({"paper_id": "tiny_process_paper"})
            assert len(stored["ids"]) == len(chunks)
            assert (
                stored["metadatas"][0]["embedding_provider"]
                == file_processor_module.EMBEDDING_PROVIDER
            )
            assert stored["metadatas"][0]["embedding_model"] == file_processor_module._embedding_model_name()
        finally:
            bm25.close()

    def test_process_paper_with_fast_parser_and_generated_pdf(
        self, tmp_path: Path, tmp_chroma_dir: Path, tmp_index_db: Path
    ):
        """Fast parser smoke test with a fake embedder."""
        pdf_path = tmp_path / "tiny_process_fast_parser.pdf"
        _write_tiny_pdf(pdf_path)

        chroma = ChromaStore(str(tmp_chroma_dir), "test_process_real_marker")
        bm25 = BM25Index(tmp_index_db)
        try:
            chunks = process_paper(
                file_path=pdf_path,
                paper_id="tiny_process_fast_parser",
                paper_title="Tiny Process Paper",
                chroma_store=chroma,
                bm25_index=bm25,
                embedder=FakeEmbedder(),
            )

            assert chunks
            assert chroma.count() == len(chunks)
            stored_chunks = bm25.load_all_chunks()
            assert stored_chunks
            assert any("attention" in text.lower() for _, text in stored_chunks)
        finally:
            bm25.close()

    def test_process_paper_can_skip_vector_embedding(
        self, tmp_path: Path, tmp_chroma_dir: Path, tmp_index_db: Path, monkeypatch
    ):
        pdf_path = tmp_path / "tiny_process_no_vector.pdf"
        _write_tiny_pdf(pdf_path)
        monkeypatch.setattr(file_processor_module, "ENABLE_VECTOR_INDEX", False)

        chroma = ChromaStore(str(tmp_chroma_dir), "test_process_no_vector")
        bm25 = BM25Index(tmp_index_db)
        try:
            chunks = process_paper(
                file_path=pdf_path,
                paper_id="tiny_process_no_vector",
                paper_title="Tiny Process Paper",
                chroma_store=chroma,
                bm25_index=bm25,
                embedder=None,
            )

            assert chunks
            assert chroma.count() == len(chunks)
            stored = chroma.get_by_metadata({"paper_id": "tiny_process_no_vector"})
            assert stored["metadatas"][0]["embedding_provider"] == "placeholder"
            assert stored["metadatas"][0]["embedding_model"] == "placeholder"
            assert bm25.load_all_chunks()
        finally:
            bm25.close()
