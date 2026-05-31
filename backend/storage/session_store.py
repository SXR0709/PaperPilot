"""Session 持久化：JSONL 对话历史 + index.json + state.json。设计文档 §3.8。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from backend.harness.models import Message


@dataclass
class SessionMeta:
    session_id: str
    name: str
    created_at: str
    last_updated: str


class SessionStore:
    def __init__(self, sessions_dir: str | Path):
        self._dir = Path(sessions_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / "index.json"
        if not self._index_path.exists():
            self._index_path.write_text("[]", encoding="utf-8")

    # ── 对话历史（JSONL） ─────────────────────────────────────

    def _jsonl_path(self, session_id: str) -> Path:
        return self._dir / f"{session_id}.jsonl"

    def append_message(self, session_id: str, message: Message) -> None:
        record = message.to_dict()
        record["ts"] = datetime.now(timezone.utc).isoformat()
        path = self._jsonl_path(session_id)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._touch_session(session_id)

    def load_messages(self, session_id: str) -> list[Message]:
        path = self._jsonl_path(session_id)
        if not path.exists():
            return []
        messages: list[Message] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                d.pop("ts", None)
                messages.append(Message.from_dict(d))
        return messages

    # ── 运行时状态 ────────────────────────────────────────────

    def _state_path(self, session_id: str) -> Path:
        return self._dir / f"{session_id}_state.json"

    def save_state(self, session_id: str, state: dict) -> None:
        path = self._state_path(session_id)
        path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")

    def load_state(self, session_id: str) -> dict | None:
        path = self._state_path(session_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def delete_state(self, session_id: str) -> None:
        path = self._state_path(session_id)
        if path.exists():
            path.unlink()

    # ── Session 索引 ──────────────────────────────────────────

    def _load_index(self) -> list[dict]:
        return json.loads(self._index_path.read_text(encoding="utf-8"))

    def _save_index(self, index: list[dict]) -> None:
        self._index_path.write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def list_sessions(self) -> list[SessionMeta]:
        index = self._load_index()
        index.sort(key=lambda s: s.get("last_updated", ""), reverse=True)
        return [
            SessionMeta(
                session_id=s["session_id"],
                name=s["name"],
                created_at=s["created_at"],
                last_updated=s["last_updated"],
            )
            for s in index
        ]

    def create_session(self, session_id: str, name: str = "新会话") -> SessionMeta:
        now = datetime.now(timezone.utc).isoformat()
        meta = SessionMeta(
            session_id=session_id,
            name=name,
            created_at=now,
            last_updated=now,
        )
        index = self._load_index()
        index.append(
            {
                "session_id": meta.session_id,
                "name": meta.name,
                "created_at": meta.created_at,
                "last_updated": meta.last_updated,
            }
        )
        self._save_index(index)
        return meta

    def update_session_name(self, session_id: str, name: str) -> None:
        index = self._load_index()
        for s in index:
            if s["session_id"] == session_id:
                s["name"] = name
                break
        self._save_index(index)

    def delete_session(self, session_id: str) -> None:
        jsonl = self._jsonl_path(session_id)
        if jsonl.exists():
            jsonl.unlink()
        state = self._state_path(session_id)
        if state.exists():
            state.unlink()
        index = self._load_index()
        index = [s for s in index if s["session_id"] != session_id]
        self._save_index(index)

    def session_exists(self, session_id: str) -> bool:
        index = self._load_index()
        return any(s["session_id"] == session_id for s in index)

    def _touch_session(self, session_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        index = self._load_index()
        for s in index:
            if s["session_id"] == session_id:
                s["last_updated"] = now
                break
        self._save_index(index)
