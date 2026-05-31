"""Trace DB：LLM 调用和工具调用记录。设计文档 §10.4。"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass
class LLMCallRecord:
    id: int | None
    session_id: str
    step: int
    ts_start: str
    ts_end: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    has_tool_calls: int = 0  # 0/1
    finish_reason: str | None = None


@dataclass
class ToolSpanRecord:
    id: int | None
    session_id: str
    call_id: str
    tool_name: str
    ts_start: str
    ts_end: str | None = None
    status: str | None = None  # "success" | "failure"
    error_code: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class TraceDB:
    def __init__(self, db_path: str | Path):
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS llm_calls (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id     TEXT    NOT NULL,
                step           INTEGER NOT NULL,
                ts_start       TEXT    NOT NULL,
                ts_end         TEXT,
                model          TEXT,
                input_tokens   INTEGER,
                output_tokens  INTEGER,
                has_tool_calls INTEGER,
                finish_reason  TEXT
            );

            CREATE TABLE IF NOT EXISTS tool_spans (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id     TEXT    NOT NULL,
                call_id        TEXT    NOT NULL,
                tool_name      TEXT    NOT NULL,
                ts_start       TEXT    NOT NULL,
                ts_end         TEXT,
                status         TEXT,
                error_code     TEXT,
                input_tokens   INTEGER,
                output_tokens  INTEGER
            );

            CREATE INDEX IF NOT EXISTS idx_llm_session  ON llm_calls(session_id);
            CREATE INDEX IF NOT EXISTS idx_tool_session ON tool_spans(session_id);
            CREATE INDEX IF NOT EXISTS idx_tool_call_id ON tool_spans(call_id);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ── LLM Calls ─────────────────────────────────────────────

    def insert_llm_call(self, record: LLMCallRecord) -> int:
        cur = self._conn.execute(
            """INSERT INTO llm_calls
               (session_id, step, ts_start, ts_end, model, input_tokens,
                output_tokens, has_tool_calls, finish_reason)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.session_id,
                record.step,
                record.ts_start,
                record.ts_end,
                record.model,
                record.input_tokens,
                record.output_tokens,
                record.has_tool_calls,
                record.finish_reason,
            ),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def update_llm_call(
        self,
        row_id: int,
        ts_end: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        has_tool_calls: int | None = None,
        finish_reason: str | None = None,
    ) -> None:
        updates: list[str] = []
        params: list = []
        if ts_end is not None:
            updates.append("ts_end = ?")
            params.append(ts_end)
        if input_tokens is not None:
            updates.append("input_tokens = ?")
            params.append(input_tokens)
        if output_tokens is not None:
            updates.append("output_tokens = ?")
            params.append(output_tokens)
        if has_tool_calls is not None:
            updates.append("has_tool_calls = ?")
            params.append(has_tool_calls)
        if finish_reason is not None:
            updates.append("finish_reason = ?")
            params.append(finish_reason)

        if not updates:
            return
        params.append(row_id)
        self._conn.execute(
            f"UPDATE llm_calls SET {', '.join(updates)} WHERE id = ?", params
        )
        self._conn.commit()

    def get_llm_calls_by_session(self, session_id: str) -> list[LLMCallRecord]:
        rows = self._conn.execute(
            "SELECT * FROM llm_calls WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        return [self._row_to_llm_call(r) for r in rows]

    # ── Tool Spans ────────────────────────────────────────────

    def insert_tool_span(self, record: ToolSpanRecord) -> int:
        cur = self._conn.execute(
            """INSERT INTO tool_spans
               (session_id, call_id, tool_name, ts_start, ts_end,
                status, error_code, input_tokens, output_tokens)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.session_id,
                record.call_id,
                record.tool_name,
                record.ts_start,
                record.ts_end,
                record.status,
                record.error_code,
                record.input_tokens,
                record.output_tokens,
            ),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def update_tool_span(
        self,
        call_id: str,
        ts_end: str | None = None,
        status: str | None = None,
        error_code: str | None = None,
        output_tokens: int | None = None,
    ) -> None:
        updates: list[str] = []
        params: list = []
        if ts_end is not None:
            updates.append("ts_end = ?")
            params.append(ts_end)
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if error_code is not None:
            updates.append("error_code = ?")
            params.append(error_code)
        if output_tokens is not None:
            updates.append("output_tokens = ?")
            params.append(output_tokens)

        if not updates:
            return
        params.append(call_id)
        self._conn.execute(
            f"UPDATE tool_spans SET {', '.join(updates)} WHERE call_id = ?", params
        )
        self._conn.commit()

    def get_tool_spans_by_session(self, session_id: str) -> list[ToolSpanRecord]:
        rows = self._conn.execute(
            "SELECT * FROM tool_spans WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        return [self._row_to_tool_span(r) for r in rows]

    def get_tool_span_by_call_id(self, call_id: str) -> ToolSpanRecord | None:
        row = self._conn.execute(
            "SELECT * FROM tool_spans WHERE call_id = ?", (call_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_tool_span(row)

    # ── 内部转换 ──────────────────────────────────────────────

    @staticmethod
    def _row_to_llm_call(row: sqlite3.Row) -> LLMCallRecord:
        return LLMCallRecord(
            id=row["id"],
            session_id=row["session_id"],
            step=row["step"],
            ts_start=row["ts_start"],
            ts_end=row["ts_end"],
            model=row["model"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            has_tool_calls=row["has_tool_calls"],
            finish_reason=row["finish_reason"],
        )

    @staticmethod
    def _row_to_tool_span(row: sqlite3.Row) -> ToolSpanRecord:
        return ToolSpanRecord(
            id=row["id"],
            session_id=row["session_id"],
            call_id=row["call_id"],
            tool_name=row["tool_name"],
            ts_start=row["ts_start"],
            ts_end=row["ts_end"],
            status=row["status"],
            error_code=row["error_code"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
        )
