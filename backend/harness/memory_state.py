"""Message and runtime-state persistence helpers."""

from __future__ import annotations

from typing import Any

from backend.harness.models import Message
from backend.storage.session_store import SessionStore


class MemoryState:
    def __init__(self, session_store: SessionStore, qwen_client: Any | None = None):
        self.session_store = session_store
        self.qwen_client = qwen_client

    def append_message(self, session_id: str, message: Message) -> None:
        self._ensure_session(session_id)
        self.session_store.append_message(session_id, message)

    def load_messages(self, session_id: str) -> list[Message]:
        return self.session_store.load_messages(session_id)

    def save_state(self, session_id: str, state: dict) -> None:
        self._ensure_session(session_id)
        self.session_store.save_state(session_id, state)

    def load_state(self, session_id: str) -> dict | None:
        return self.session_store.load_state(session_id)

    def set_reading_in_progress(self, session_id: str, state: dict) -> None:
        existing = self.load_state(session_id) or {}
        existing["reading_in_progress"] = state
        self.save_state(session_id, existing)

    def clear_reading_in_progress(self, session_id: str) -> None:
        existing = self.load_state(session_id) or {}
        existing.pop("reading_in_progress", None)
        if existing:
            self.save_state(session_id, existing)
        else:
            self.session_store.delete_state(session_id)

    async def auto_name_session(
        self, session_id: str, first_turn_messages: list[Message]
    ) -> str:
        self._ensure_session(session_id)
        fallback = self._fallback_name(first_turn_messages)
        if self.qwen_client is None:
            name = fallback
        else:
            payload = "\n".join(m.to_json() for m in first_turn_messages)
            name = await self.qwen_client.complete(
                system="请为这段论文分析对话生成一个 12 字以内的中文标题，只输出标题。",
                user=payload,
                max_tokens=32,
            )
            name = name.strip() or fallback
        self.session_store.update_session_name(session_id, name)
        return name

    def _ensure_session(self, session_id: str) -> None:
        if not self.session_store.session_exists(session_id):
            self.session_store.create_session(session_id)

    @staticmethod
    def _fallback_name(messages: list[Message]) -> str:
        for message in messages:
            if message.role == "user" and message.content:
                return message.content[:20]
        return "新会话"
