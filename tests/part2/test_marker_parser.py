"""PDF parser smoke tests.

The default parser should stay lightweight. Marker is kept as an explicit,
manual fallback because it may load or download OCR/layout models.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.knowledge.marker_parser import (
    extract_headers,
    normalize_pdf_markdown,
    parse_pdf,
    parse_pdf_with_marker,
)


def _write_tiny_pdf(path: Path) -> None:
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Tiny Paper", fontsize=18)
    page.insert_text((72, 120), "Abstract", fontsize=14)
    page.insert_text((72, 145), "This paper validates PDF parsing.", fontsize=11)
    page.insert_text((72, 190), "Methods", fontsize=14)
    page.insert_text((72, 215), "We test the parser with a generated PDF.", fontsize=11)
    doc.save(path)
    doc.close()


class TestExtractHeaders:
    def test_extracts_level_title_and_line(self):
        headers = extract_headers(
            "# Paper Title\n\n"
            "intro\n"
            "## Methods\n"
            "### Model Details ###\n"
            "plain text\n"
        )

        assert headers == [
            {"level": 1, "title": "Paper Title", "line": 1},
            {"level": 2, "title": "Methods", "line": 4},
            {"level": 3, "title": "Model Details", "line": 5},
        ]

    def test_ignores_non_headers(self):
        assert extract_headers("plain text\nnot # a header") == []


class TestNormalizePdfMarkdown:
    def test_promotes_common_section_headings(self):
        markdown = normalize_pdf_markdown(
            "Abstract. This paper validates parsing.\n"
            "I. INTRODUCTION\n"
            "More text.\n"
            "3. Methods\n"
            "Method text."
        )

        assert "## Abstract\n\nThis paper validates parsing." in markdown
        assert "## Introduction" in markdown
        assert "## Methods" in markdown


def test_parse_pdf_default_is_fast_and_returns_markdown(tmp_path: Path):
    pdf_path = tmp_path / "tiny_paper.pdf"
    _write_tiny_pdf(pdf_path)

    result = parse_pdf(pdf_path)

    assert result.markdown.strip()
    assert "Tiny Paper" in result.markdown or "Abstract" in result.markdown
    assert result.metadata["parser"] in {"markitdown", "pymupdf"}
    assert result.metadata["page_count"] >= 1
    assert result.metadata["header_count"] == len(result.headers)


def test_parse_pdf_falls_back_to_pymupdf(monkeypatch, tmp_path: Path):
    pdf_path = tmp_path / "tiny_paper.pdf"
    _write_tiny_pdf(pdf_path)

    def fail_markitdown(_):
        raise RuntimeError("markitdown unavailable")

    monkeypatch.setattr(
        "backend.knowledge.marker_parser.parse_pdf_with_markitdown",
        fail_markitdown,
    )

    result = parse_pdf(pdf_path)

    assert result.metadata["parser"] == "pymupdf"
    assert "Tiny Paper" in result.markdown


@pytest.mark.model
def test_parse_pdf_with_real_marker_returns_markdown_and_metadata(tmp_path: Path):
    """Real Marker smoke test; run manually with ``pytest -m model``."""
    pytest.importorskip("marker")
    pdf_path = tmp_path / "tiny_paper.pdf"
    _write_tiny_pdf(pdf_path)

    result = parse_pdf_with_marker(pdf_path)

    assert result.markdown.strip()
    assert "Tiny Paper" in result.markdown or "Abstract" in result.markdown
    assert result.metadata["parser"] == "marker"
    assert result.metadata["page_count"] >= 1
    assert result.metadata["header_count"] == len(result.headers)
