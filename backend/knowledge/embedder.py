"""BGE-M3 本地 Embedding。设计文档 §5.1。"""

from __future__ import annotations

import logging
import time
import json
from pathlib import Path
from typing import Any
from urllib import request

import numpy as np

from backend.config import (
    BGE_EMBED_BATCH_SIZE,
    BGE_EMBED_MAX_LENGTH,
    BGE_QUERY_MAX_LENGTH,
    DASHSCOPE_API_BASE,
    DASHSCOPE_EMBED_BATCH_SIZE,
    DASHSCOPE_EMBEDDING_DIMENSIONS,
    DASHSCOPE_EMBEDDING_MODEL,
    DASHSCOPE_RERANK_MODEL,
    QWEN_API_BASE,
)

logger = logging.getLogger(__name__)


class Embedder:
    """BGE-M3 embedding 封装。"""

    def __init__(self, model_path: str | Path):
        from FlagEmbedding import BGEM3FlagModel

        logger.info("Loading BGE-M3 from %s ...", model_path)
        self._model = BGEM3FlagModel(str(model_path), use_fp16=True)
        logger.info("BGE-M3 loaded.")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量生成 embedding。

        Args:
            texts: 文本列表

        Returns:
            embedding 列表，每个维度 1024
        """
        if not texts:
            return []
        start = time.perf_counter()
        result = self._model.encode(
            texts,
            batch_size=BGE_EMBED_BATCH_SIZE,
            max_length=BGE_EMBED_MAX_LENGTH,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        dense = result["dense_vecs"]
        logger.info(
            "Embedded %d texts in %.2fs (batch_size=%d, max_length=%d)",
            len(texts),
            time.perf_counter() - start,
            BGE_EMBED_BATCH_SIZE,
            BGE_EMBED_MAX_LENGTH,
        )
        if isinstance(dense, np.ndarray):
            return dense.tolist()
        return dense

    def embed_query(self, query: str) -> list[float]:
        """单条 query embedding。"""
        result = self._model.encode(
            [query],
            batch_size=1,
            max_length=BGE_QUERY_MAX_LENGTH,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        dense = result["dense_vecs"]
        if isinstance(dense, np.ndarray):
            return dense.tolist()[0]
        return dense[0]


class Reranker:
    """BGE-Reranker-v2-m3 精排。"""

    def __init__(self, model_path: str | Path):
        from FlagEmbedding import FlagReranker

        logger.info("Loading BGE-Reranker from %s ...", model_path)
        self._model = FlagReranker(str(model_path), use_fp16=True)
        logger.info("BGE-Reranker loaded.")

    def rerank(
        self,
        query: str,
        passages: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        """精排，返回 (原始索引, 分数) 按分数降序。"""
        if not passages:
            return []
        pairs = [[query, p] for p in passages]
        scores = self._model.compute_score(pairs, normalize=True)
        if isinstance(scores, (int, float)):
            scores = [scores]
        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        return indexed_scores[:top_k]


class DashScopeEmbedder:
    """DashScope text-embedding-v4 provider."""

    def __init__(
        self,
        api_key: str,
        model: str = DASHSCOPE_EMBEDDING_MODEL,
        dimensions: int = DASHSCOPE_EMBEDDING_DIMENSIONS,
        base_url: str = QWEN_API_BASE,
        batch_size: int = DASHSCOPE_EMBED_BATCH_SIZE,
        client: Any | None = None,
    ):
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY or QWEN_API_KEY is required for DashScope embedding")
        _validate_ascii_api_key(api_key, "DashScope embedding")
        self._model = model
        self._dimensions = dimensions
        self._batch_size = min(max(1, batch_size), 10)
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, base_url=base_url)
        self._client = client

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        start = time.perf_counter()
        vectors: list[list[float]] = []
        for pos in range(0, len(texts), self._batch_size):
            batch = texts[pos : pos + self._batch_size]
            response = self._client.embeddings.create(
                model=self._model,
                input=batch,
                dimensions=self._dimensions,
            )
            items = sorted(response.data, key=lambda item: item.index)
            vectors.extend([item.embedding for item in items])

        logger.info(
            "Embedded %d texts via DashScope in %.2fs (model=%s, dimensions=%d, batch_size=%d)",
            len(texts),
            time.perf_counter() - start,
            self._model,
            self._dimensions,
            self._batch_size,
        )
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query])[0]


class DashScopeReranker:
    """DashScope qwen3-rerank provider."""

    def __init__(
        self,
        api_key: str,
        model: str = DASHSCOPE_RERANK_MODEL,
        base_api_url: str = DASHSCOPE_API_BASE,
        urlopen: Any | None = None,
    ):
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY or QWEN_API_KEY is required for DashScope rerank")
        _validate_ascii_api_key(api_key, "DashScope rerank")
        self._api_key = api_key
        self._model = model
        self._endpoint = f"{base_api_url.rstrip('/')}/services/rerank/text-rerank/text-rerank"
        self._urlopen = urlopen or request.urlopen

    def rerank(
        self,
        query: str,
        passages: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        if not passages:
            return []
        payload = {
            "model": self._model,
            "input": {
                "query": query,
                "documents": passages,
            },
            "parameters": {
                "return_documents": False,
                "top_n": min(top_k, len(passages)),
            },
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = request.Request(
            self._endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        start = time.perf_counter()
        with self._urlopen(req, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))

        results = data.get("output", {}).get("results", [])
        reranked = [
            (int(item["index"]), float(item["relevance_score"]))
            for item in results
            if "index" in item and "relevance_score" in item
        ]
        reranked.sort(key=lambda item: item[1], reverse=True)
        logger.info(
            "Reranked %d passages via DashScope in %.2fs (model=%s)",
            len(passages),
            time.perf_counter() - start,
            self._model,
        )
        return reranked[:top_k]


def _validate_ascii_api_key(api_key: str, label: str) -> None:
    if any(ord(ch) >= 128 for ch in api_key):
        raise RuntimeError(
            f"{label} API key contains non-ASCII characters; check .env for Chinese placeholders or punctuation"
        )
