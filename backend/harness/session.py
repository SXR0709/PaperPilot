"""Runtime session objects and connection registry."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from backend.harness.models import Message


@dataclass
class Session:
    session_id: str
    websocket: Any
    messages: list[Message] = field(default_factory=list)
    hil_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    interaction_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    stop_requested: bool = False
    reading_in_progress: dict | None = None

    async def send_event(self, event: Any) -> None:
        if self.websocket is None:
            return
        payload = event.to_json() if hasattr(event, "to_json") else event
        try:
            if hasattr(self.websocket, "send_text"):
                await self.websocket.send_text(payload)
            elif hasattr(self.websocket, "send_json"):
                await self.websocket.send_json(payload)
            elif hasattr(self.websocket, "append"):
                self.websocket.append(payload)
        except Exception:
            pass


_sessions: dict[str, Session] = {}


async def on_connect(
    websocket: Any,
    session_id: str,
    messages: list[Message] | None = None,
    reading_in_progress: dict | None = None,
) -> Session:
    session = Session(
        session_id=session_id,
        websocket=websocket,
        messages=messages or [],
        reading_in_progress=reading_in_progress,
    )
    _sessions[session_id] = session
    return session


async def on_disconnect(session_id: str) -> None:
    session = _sessions.pop(session_id, None)
    if session:
        session.stop_requested = True


def get_session(session_id: str) -> Session | None:
    return _sessions.get(session_id)


def clear_sessions() -> None:
    _sessions.clear()
