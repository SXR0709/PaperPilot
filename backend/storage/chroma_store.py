"""ChromaDB papers collection 读写。设计文档 §3.8 papers collection。"""

from __future__ import annotations

from typing import Any

import chromadb


class ChromaStore:
    def __init__(self, persist_dir: str, collection_name: str = "papers"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def collection(self) -> chromadb.Collection:
        return self._collection

    # ── 写入 ──────────────────────────────────────────────────

    def add_chunks(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        self._collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    # ── 查询 ──────────────────────────────────────────────────

    def query_by_vector(
        self,
        embedding: list[float],
        top_k: int = 20,
        where: dict | None = None,
    ) -> dict:
        kwargs: dict[str, Any] = {
            "query_embeddings": [embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        return self._collection.query(**kwargs)

    def get_by_ids(self, chunk_ids: list[str]) -> dict:
        return self._collection.get(
            ids=chunk_ids,
            include=["documents", "metadatas"],
        )

    def get_by_metadata(
        self,
        where: dict[str, Any],
        limit: int | None = None,
    ) -> dict:
        kwargs: dict[str, Any] = {
            "where": where,
            "include": ["documents", "metadatas"],
        }
        if limit is not None:
            kwargs["limit"] = limit
        return self._collection.get(**kwargs)

    # ── 删除 ──────────────────────────────────────────────────

    def delete_by_paper_id(self, paper_id: str) -> None:
        self._collection.delete(where={"paper_id": paper_id})

    # ── 更新 ──────────────────────────────────────────────────

    def update_metadata(self, chunk_ids: list[str], metadatas: list[dict]) -> None:
        self._collection.update(ids=chunk_ids, metadatas=metadatas)

    # ── 统计 ──────────────────────────────────────────────────

    def count(self) -> int:
        return self._collection.count()
