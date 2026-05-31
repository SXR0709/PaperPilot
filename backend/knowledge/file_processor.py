"""论文上传处理编排。设计文档 §5.1 整体流程。

hash 去重 → PDF 解析 → 章节标准化 → 切块 → Embedding → 写入 ChromaDB → 更新 BM25。
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

from backend.config import (
    BGE_EMBEDDING_DIM,
    DASHSCOPE_EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    ENABLE_VECTOR_INDEX,
)
from backend.knowledge.chunker import Chunk, chunk_document
from backend.knowledge.embedder import Embedder
from backend.knowledge.marker_parser import parse_pdf
from backend.storage.bm25_index import BM25Index, PaperRecord
from backend.storage.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


def compute_file_hash(file_path: str | Path) -> str:
    """计算文件 SHA256 hash。"""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            sha.update(block)
    return sha.hexdigest()


def generate_paper_id(filename: str, existing_ids: set[str] | None = None) -> str:
    """从文件名生成 paper_id。

    去扩展名、空格转下划线、转小写；同名冲突追加 _2, _3。
    """
    stem = Path(filename).stem
    base = stem.replace(" ", "_").lower()
    # 清理特殊字符
    base = "".join(c for c in base if c.isalnum() or c == "_")
    if not base:
        base = "paper"

    if existing_ids is None:
        return base

    if base not in existing_ids:
        return base

    counter = 2
    while f"{base}_{counter}" in existing_ids:
        counter += 1
    return f"{base}_{counter}"


def process_paper(
    file_path: str | Path,
    paper_id: str,
    paper_title: str,
    chroma_store: ChromaStore,
    bm25_index: BM25Index,
    embedder: Embedder | None,
) -> list[Chunk]:
    """处理单篇论文：解析 → 切块 → Embedding → 写入。

    不含 hash 去重检查（调用方负责）。
    不含 paper_db 状态更新（调用方负责）。

    Returns:
        切块结果列表
    """
    file_path = Path(file_path)
    t_total = time.perf_counter()
    logger.info("[index] start paper_id=%s file=%s", paper_id, file_path.name)

    # PDF parse
    t0 = time.perf_counter()
    parse_result = parse_pdf(file_path)
    logger.info(
        "[index] pdf_parse elapsed=%.2fs chars=%d",
        time.perf_counter() - t0,
        len(parse_result.markdown),
    )

    # Chunking
    t0 = time.perf_counter()
    chunks = chunk_document(
        markdown=parse_result.markdown,
        paper_id=paper_id,
        paper_title=paper_title,
    )
    logger.info(
        "[index] chunking elapsed=%.2fs chunks=%d",
        time.perf_counter() - t0,
        len(chunks),
    )

    if not chunks:
        logger.info("[index] no_chunks paper_id=%s", paper_id)
        return []

    # Embedding
    t0 = time.perf_counter()
    texts = [c.text for c in chunks]
    if ENABLE_VECTOR_INDEX:
        if embedder is None:
            raise RuntimeError("Embedding model is required when PAPER_AGENT_VECTOR_INDEX is enabled")
        embeddings = embedder.embed(texts)
        logger.info(
            "[index] embedding elapsed=%.2fs vectors=%d",
            time.perf_counter() - t0,
            len(embeddings),
        )
    else:
        embeddings = [_placeholder_embedding() for _ in texts]
        logger.info(
            "[index] embedding_skipped elapsed=%.2fs placeholder_vectors=%d",
            time.perf_counter() - t0,
            len(embeddings),
        )

    # ChromaDB write
    t0 = time.perf_counter()
    ids = [c.chunk_id for c in chunks]
    embedding_provider = EMBEDDING_PROVIDER if ENABLE_VECTOR_INDEX else "placeholder"
    embedding_model = _embedding_model_name() if ENABLE_VECTOR_INDEX else "placeholder"
    metadatas = [
        {
            "paper_id": c.paper_id,
            "section": c.section,
            "chunk_index": c.chunk_index,
            "page": c.page,
            "chunk_id": c.chunk_id,
            "embedding_provider": embedding_provider,
            "embedding_model": embedding_model,
        }
        for c in chunks
    ]
    chroma_store.add_chunks(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    logger.info("[index] chroma_write elapsed=%.2fs", time.perf_counter() - t0)

    # BM25 update
    t0 = time.perf_counter()
    bm25_chunks = [(c.chunk_id, c.paper_id, c.text) for c in chunks]
    bm25_index.add_chunks(bm25_chunks)
    logger.info("[index] bm25_update elapsed=%.2fs", time.perf_counter() - t0)

    logger.info(
        "[index] complete paper_id=%s elapsed=%.2fs chunks=%d",
        paper_id,
        time.perf_counter() - t_total,
        len(chunks),
    )
    return chunks


def _placeholder_embedding() -> list[float]:
    vector = [0.0] * BGE_EMBEDDING_DIM
    vector[0] = 1.0
    return vector


def _embedding_model_name() -> str:
    if EMBEDDING_PROVIDER == "dashscope":
        return DASHSCOPE_EMBEDDING_MODEL
    return EMBEDDING_PROVIDER
