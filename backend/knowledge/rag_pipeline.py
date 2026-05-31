"""RAG 检索管道：双路召回 + RRF + Reranker。设计文档 §5.2。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from backend.config import (
    BM25_RECALL_TOP_K,
    DEFAULT_RERANKER_TOP_K,
    RRF_K,
    VECTOR_RECALL_TOP_K,
)
from backend.knowledge.embedder import Embedder, Reranker
from backend.storage.bm25_index import BM25Index
from backend.storage.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


@dataclass
class RankedChunk:
    chunk_id: str
    paper_id: str
    section: str
    text: str
    score: float
    page: int


class RAGPipeline:
    def __init__(
        self,
        chroma_store: ChromaStore,
        bm25_index: BM25Index,
        embedder: Embedder | None,
        reranker: Reranker | None,
    ):
        self._chroma = chroma_store
        self._bm25 = bm25_index
        self._embedder = embedder
        self._reranker = reranker

    def search(
        self,
        query: str,
        paper_id: str | None = None,
        section: str | None = None,
        top_k: int = DEFAULT_RERANKER_TOP_K,
    ) -> list[RankedChunk]:
        """完整检索流程：双路召回 → RRF → Reranker。"""
        # ① 构建 filter
        where = self._build_where(paper_id, section)

        # ② 双路召回
        vector_results = self._vector_recall(query, where) if self._embedder else []
        bm25_results = self._bm25_recall(query, paper_id, section)

        # ③ RRF 融合
        fused = self._rrf_fuse(vector_results, bm25_results)
        if not fused:
            return []

        # ④ 取回候选 chunk 的完整文本
        candidate_ids = [cid for cid, _ in fused]
        chunks_data = self._chroma.get_by_ids(candidate_ids)

        id_to_doc: dict[str, str] = {}
        id_to_meta: dict[str, dict] = {}
        for i, cid in enumerate(chunks_data["ids"]):
            id_to_doc[cid] = chunks_data["documents"][i]
            id_to_meta[cid] = chunks_data["metadatas"][i]

        # ⑤ Reranker 精排
        valid_ids = [cid for cid in candidate_ids if cid in id_to_doc]
        valid_texts = [id_to_doc[cid] for cid in valid_ids]

        if not valid_texts:
            return []

        if self._reranker:
            reranked = self._reranker.rerank(query, valid_texts, top_k=top_k)
        else:
            fused_score_by_id = dict(fused)
            reranked = [
                (idx, fused_score_by_id.get(cid, 0.0))
                for idx, cid in enumerate(valid_ids)
            ][:top_k]

        results: list[RankedChunk] = []
        for orig_idx, score in reranked:
            cid = valid_ids[orig_idx]
            meta = id_to_meta[cid]
            results.append(RankedChunk(
                chunk_id=cid,
                paper_id=meta.get("paper_id", ""),
                section=meta.get("section", ""),
                text=id_to_doc[cid],
                score=float(score),
                page=meta.get("page", 1),
            ))

        return results

    def _vector_recall(
        self, query: str, where: dict | None
    ) -> list[tuple[str, int]]:
        """向量检索，返回 (chunk_id, rank) 列表。"""
        embedding = self._embedder.embed_query(query)
        result = self._chroma.query_by_vector(
            embedding=embedding, top_k=VECTOR_RECALL_TOP_K, where=where
        )
        ids = result["ids"][0] if result["ids"] else []
        return [(cid, rank) for rank, cid in enumerate(ids)]

    def _bm25_recall(
        self,
        query: str,
        paper_id: str | None,
        section: str | None,
    ) -> list[tuple[str, int]]:
        """BM25 检索，返回 (chunk_id, rank) 列表。"""
        results = self._bm25.search(
            query, top_k=BM25_RECALL_TOP_K, paper_id=paper_id, section=section
        )
        return [(cid, rank) for rank, (cid, _score) in enumerate(results)]

    def _rrf_fuse(
        self,
        vector_results: list[tuple[str, int]],
        bm25_results: list[tuple[str, int]],
    ) -> list[tuple[str, float]]:
        """RRF 融合，返回 (chunk_id, rrf_score) 按分数降序。"""
        scores: dict[str, float] = {}
        for cid, rank in vector_results:
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        for cid, rank in bm25_results:
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)

        fused = list(scores.items())
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused

    @staticmethod
    def _build_where(
        paper_id: str | None, section: str | None
    ) -> dict | None:
        conditions: list[dict] = []
        if paper_id:
            conditions.append({"paper_id": {"$eq": paper_id}})
        if section:
            conditions.append({"section": {"$eq": section}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}
