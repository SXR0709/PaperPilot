"""PDF to Markdown parsing.

The default parser is intentionally lightweight. Marker/Surya is still
available as an explicit fallback, but it is too slow and model-heavy for the
common text-PDF upload path.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

MIN_TEXT_CHARS = 80
MARKER_FALLBACK_ENV = "PAPER_AGENT_ENABLE_MARKER_FALLBACK"
PARSER_ENV = "PAPER_AGENT_PDF_PARSER"


@dataclass
class ParseResult:
    markdown: str
    metadata: dict
    headers: list[dict]


def parse_pdf(pdf_path: str | Path) -> ParseResult:
    """Convert a PDF to Markdown.

    Default order:
    1. MarkItDown: fast, markdown-oriented, no OCR/layout model download.
    2. PyMuPDF: ultra-fast text fallback.
    3. Marker: only when ``PAPER_AGENT_ENABLE_MARKER_FALLBACK=1`` or
       ``PAPER_AGENT_PDF_PARSER=marker``.
    """
    pdf_path = Path(pdf_path)
    parser = os.getenv(PARSER_ENV, "auto").strip().lower()
    last_error: Exception | None = None

    if parser not in {"auto", "markitdown", "pymupdf", "marker"}:
        raise ValueError(
            f"Unsupported {PARSER_ENV}={parser!r}; expected auto/markitdown/pymupdf/marker"
        )

    candidates: list[Callable[[Path], ParseResult]] = []
    if parser in {"auto", "markitdown"}:
        candidates.append(parse_pdf_with_markitdown)
    if parser in {"auto", "pymupdf"}:
        candidates.append(parse_pdf_with_pymupdf)
    if parser == "marker" or (
        parser == "auto" and os.getenv(MARKER_FALLBACK_ENV) == "1"
    ):
        candidates.append(parse_pdf_with_marker)

    for candidate in candidates:
        try:
            result = candidate(pdf_path)
        except Exception as exc:  # pragma: no cover - exercised via fallback tests
            last_error = exc
            logger.warning(
                "PDF parser %s failed for %s: %s",
                candidate.__name__,
                pdf_path,
                exc,
            )
            continue
        if _has_enough_text(result.markdown):
            return result
        last_error = ValueError(
            f"{candidate.__name__} produced too little text "
            f"({len(result.markdown.strip())} chars)"
        )
        logger.warning("%s", last_error)

    if last_error:
        raise RuntimeError(
            f"Could not extract readable text from PDF {pdf_path}. "
            "If this is a scanned PDF, set PAPER_AGENT_ENABLE_MARKER_FALLBACK=1 "
            "after fixing Marker/Surya model compatibility."
        ) from last_error
    raise RuntimeError(f"No parser candidates configured for PDF {pdf_path}")


def parse_pdf_with_markitdown(pdf_path: str | Path) -> ParseResult:
    """Parse a text PDF via MarkItDown."""
    pdf_path = Path(pdf_path)
    from markitdown import MarkItDown

    converted = MarkItDown().convert(str(pdf_path))
    raw = getattr(converted, "text_content", "") or ""
    markdown = normalize_pdf_markdown(raw)
    return _build_result(
        markdown=markdown,
        parser="markitdown",
        page_count=_page_count(pdf_path),
    )


def parse_pdf_with_pymupdf(pdf_path: str | Path) -> ParseResult:
    """Parse a text PDF via PyMuPDF."""
    pdf_path = Path(pdf_path)
    fitz = __import__("fitz")
    doc = fitz.open(pdf_path)
    try:
        page_texts = [page.get_text("text") for page in doc]
        markdown = normalize_pdf_markdown("\n\n".join(page_texts))
        return _build_result(
            markdown=markdown,
            parser="pymupdf",
            page_count=doc.page_count,
        )
    finally:
        doc.close()


def parse_pdf_with_marker(pdf_path: str | Path) -> ParseResult:
    """Parse with Marker/Surya. This is slow and model-heavy; use explicitly."""
    pdf_path = Path(pdf_path)
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict

    models = create_model_dict()
    converter = PdfConverter(artifact_dict=models)
    rendered = converter(str(pdf_path))
    page_count = len(rendered.children) if hasattr(rendered, "children") else 0
    return _build_result(
        markdown=rendered.markdown,
        parser="marker",
        page_count=page_count,
    )


def normalize_pdf_markdown(text: str) -> str:
    """Lightly normalize extracted PDF text into chunker-friendly Markdown."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    normalized_lines: list[str] = []
    for line in text.splitlines():
        stripped = re.sub(r"\s+", " ", line).strip()
        if not stripped:
            if normalized_lines and normalized_lines[-1] != "":
                normalized_lines.append("")
            continue

        heading, rest = _split_heading_prefix(stripped)
        if heading:
            normalized_lines.append(f"## {heading}")
            if rest:
                normalized_lines.append("")
                normalized_lines.append(rest)
            continue

        normalized_lines.append(stripped)

    markdown = "\n".join(normalized_lines).strip()
    return markdown + "\n" if markdown else ""


def extract_headers(markdown: str) -> list[dict]:
    """Extract Markdown ATX headers as structured metadata."""
    headers: list[dict] = []
    for line_no, line in enumerate(markdown.splitlines(), start=1):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if not match:
            continue
        headers.append(
            {
                "level": len(match.group(1)),
                "title": match.group(2).strip(),
                "line": line_no,
            }
        )
    return headers


def _build_result(markdown: str, parser: str, page_count: int) -> ParseResult:
    markdown = markdown.strip() + "\n" if markdown.strip() else ""
    headers = extract_headers(markdown)
    metadata = {
        "parser": parser,
        "page_count": page_count,
        "char_count": len(markdown),
        "header_count": len(headers),
    }
    logger.info(
        "Parsed PDF with %s: %d chars, %d headers",
        parser,
        len(markdown),
        len(headers),
    )
    return ParseResult(markdown=markdown, metadata=metadata, headers=headers)


def _page_count(pdf_path: Path) -> int:
    fitz = __import__("fitz")
    doc = fitz.open(pdf_path)
    try:
        return doc.page_count
    finally:
        doc.close()


def _has_enough_text(markdown: str) -> bool:
    return len(re.sub(r"\s+", "", markdown)) >= MIN_TEXT_CHARS


def _split_heading_prefix(line: str) -> tuple[str | None, str]:
    heading_words = (
        "experimental setup|acknowledgements|acknowledgments|related work|"
        "methodology|introduction|conclusions|experiments|experiment|"
        "background|discussion|references|abstract|methods|results|"
        "conclusion|method"
    )

    abstract_with_text = re.match(
        rf"^(abstract)\.\s+(.+)$",
        line,
        flags=re.IGNORECASE,
    )
    if abstract_with_text:
        return abstract_with_text.group(1).title(), abstract_with_text.group(2).strip()

    heading_only = re.match(
        rf"^(?:[ivxlcdm]+\.|\d+(?:\.\d+)*\.?)?\s*({heading_words})\.?$",
        line,
        flags=re.IGNORECASE,
    )
    if heading_only:
        return heading_only.group(1).title(), ""
    return None, ""
