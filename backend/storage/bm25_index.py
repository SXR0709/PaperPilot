"""BM25 内存索引 + SQLite 持久化 + papers 表 CRUD。设计文档 §3.8 / §10.3。

papers 表和 bm25_chunks 表共用 index.db。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi


@dataclass
class PaperRecord:
    paper_id: str
    filename: str
    file_path: str
    file_hash: str
    size_kb: int | None
    upload_time: str
    status: str  # "processing" | "ready" | "failed"
    fail_reason: str | None = None


class BM25Index:
    def __init__(self, db_path: str | Path):
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

        self._bm25: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._tokenized_corpus: list[list[str]] = []

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS papers (
                paper_id    TEXT PRIMARY KEY,
                filename    TEXT NOT NULL,
                file_path   TEXT NOT NULL,
                file_hash   TEXT NOT NULL UNIQUE,
                size_kb     INTEGER,
                upload_time TEXT NOT NULL,
                status      TEXT NOT NULL DEFAULT 'processing',
                fail_reason TEXT
            );

            CREATE TABLE IF NOT EXISTS bm25_chunks (
                chunk_id  TEXT PRIMARY KEY,
                paper_id  TEXT NOT NULL,
                text      TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_bm25_paper ON bm25_chunks(paper_id);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ═══════════════════════════════════════════════════════════
    #  Papers 表 CRUD
    # ═══════════════════════════════════════════════════════════

    def insert_paper(self, paper: PaperRecord) -> None:
        self._conn.execute(
            """INSERT INTO papers
               (paper_id, filename, file_path, file_hash, size_kb, upload_time, status, fail_reason)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                paper.paper_id,
                paper.filename,
                paper.file_path,
                paper.file_hash,
                paper.size_kb,
                paper.upload_time,
                paper.status,
                paper.fail_reason,
            ),
        )
        self._conn.commit()

    def get_paper(self, paper_id: str) -> PaperRecord | None:
        row = self._conn.execute(
            "SELECT * FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_paper(row)

    def list_papers(
        self,
        path: str | None = None,
        sort_by: str = "upload_time_desc",
    ) -> list[PaperRecord]:
        query = "SELECT * FROM papers"
        params: list[str] = []
        if path is not None:
            query += " WHERE file_path LIKE ?"
            params.append(f"{path}%")

        order_map = {
            "upload_time_desc": "upload_time DESC",
            "upload_time_asc": "upload_time ASC",
            "filename_asc": "filename ASC",
            "filename_desc": "filename DESC",
        }
        query += f" ORDER BY {order_map.get(sort_by, 'upload_time DESC')}"
        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_paper(r) for r in rows]

    def update_paper_status(
        self,
        paper_id: str,
        status: str,
        fail_reason: str | None = None,
    ) -> None:
        self._conn.execute(
            "UPDATE papers SET status = ?, fail_reason = ? WHERE paper_id = ?",
            (status, fail_reason, paper_id),
        )
        self._conn.commit()

    def update_paper_path(self, paper_id: str, new_path: str) -> None:
        self._conn.execute(
            "UPDATE papers SET file_path = ? WHERE paper_id = ?",
            (new_path, paper_id),
        )
        self._conn.commit()

    def delete_paper(self, paper_id: str) -> None:
        self._conn.execute("DELETE FROM papers WHERE paper_id = ?", (paper_id,))
        self._conn.commit()

    def check_hash_exists(self, file_hash: str) -> str | None:
        row = self._conn.execute(
            "SELECT paper_id FROM papers WHERE file_hash = ?", (file_hash,)
        ).fetchone()
        return row["paper_id"] if row else None

    @staticmethod
    def _row_to_paper(row: sqlite3.Row) -> PaperRecord:
        return PaperRecord(
            paper_id=row["paper_id"],
            filename=row["filename"],
            file_path=row["file_path"],
            file_hash=row["file_hash"],
            size_kb=row["size_kb"],
            upload_time=row["upload_time"],
            status=row["status"],
            fail_reason=row["fail_reason"],
        )

    # ═══════════════════════════════════════════════════════════
    #  BM25 Chunks 持久化 + 内存索引
    # ═══════════════════════════════════════════════════════════

    def add_chunks(self, chunks: list[tuple[str, str, str]]) -> None:
        """添加 chunks 到 SQLite 并更新内存索引。

        Args:
            chunks: list of (chunk_id, paper_id, text)
        """
        self._conn.executemany(
            "INSERT OR REPLACE INTO bm25_chunks (chunk_id, paper_id, text) VALUES (?, ?, ?)",
            chunks,
        )
        self._conn.commit()

        for chunk_id, _, text in chunks:
            tokens = self._tokenize(text)
            self._chunk_ids.append(chunk_id)
            self._tokenized_corpus.append(tokens)

        self._rebuild_bm25()

    def delete_chunks_by_paper(self, paper_id: str) -> None:
        self._conn.execute(
            "DELETE FROM bm25_chunks WHERE paper_id = ?", (paper_id,)
        )
        self._conn.commit()
        self.rebuild_memory_index()

    def load_all_chunks(self) -> list[tuple[str, str]]:
        """返回所有 (chunk_id, text)。"""
        rows = self._conn.execute(
            "SELECT chunk_id, text FROM bm25_chunks"
        ).fetchall()
        return [(r["chunk_id"], r["text"]) for r in rows]

    def rebuild_memory_index(self) -> None:
        """从 SQLite 重建内存 BM25 索引。启动时调用。"""
        rows = self.load_all_chunks()
        self._chunk_ids = [r[0] for r in rows]
        self._tokenized_corpus = [self._tokenize(r[1]) for r in rows]
        self._rebuild_bm25()

    def search(
        self,
        query: str,
        top_k: int = 20,
        paper_id: str | None = None,
        section: str | None = None,
    ) -> list[tuple[str, float]]:
        """BM25 检索，返回 (chunk_id, score) 列表。"""
        if self._bm25 is None or len(self._chunk_ids) == 0:
            return []

        query_tokens = self._tokenize(query)
        scores = self._bm25.get_scores(query_tokens)

        candidates = []
        for i, (cid, score) in enumerate(zip(self._chunk_ids, scores)):
            if score <= 0:
                continue
            if paper_id is not None and not cid.startswith(f"{paper_id}__"):
                continue
            if section is not None and f"__{section}__" not in cid:
                continue
            candidates.append((cid, float(score)))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    def _rebuild_bm25(self) -> None:
        if len(self._tokenized_corpus) == 0:
            self._bm25 = None
            return
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        tokens = jieba.cut(text)
        return [t.lower() for t in tokens if t.strip() and len(t.strip()) > 0]
