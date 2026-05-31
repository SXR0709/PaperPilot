"""Chat WebSocket and session REST endpoints."""

from __future__ import annotations

import asyncio
import json
import uuid

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

from backend.harness.events import ErrorEvent, TerminatedEvent
from backend.harness.session import Session, _sessions, on_connect, on_disconnect

router = APIRouter(tags=["chat"])


@router.get("/sessions")
async def list_sessions(request: Request):
    runtime = request.app.state.runtime
    _require_ready(runtime)
    return {
        "sessions": [
            {
                "session_id": s.session_id,
                "name": s.name,
                "created_at": s.created_at,
                "last_updated": s.last_updated,
            }
            for s in runtime.session_store.list_sessions()
        ]
    }


@router.delete("/sessions/{session_id}")
async def delete_session(request: Request, session_id: str):
    runtime = request.app.state.runtime
    _require_ready(runtime)
    if not runtime.session_store.session_exists(session_id):
        raise _error(404, "SESSION_NOT_FOUND", f"会话 {session_id} 不存在")

    active = _sessions.get(session_id)
    if active:
        active.stop_requested = True
        await active.send_event(TerminatedEvent(reason="会话已删除"))
        _sessions.pop(session_id, None)
    task = runtime.loop_tasks.pop(session_id, None)
    if task:
        task.cancel()
    runtime.session_store.delete_session(session_id)
    return {"session_id": session_id, "status": "deleted"}


@router.websocket("/chat")
async def chat_ws(websocket: WebSocket):
    await websocket.accept()
    runtime = websocket.app.state.runtime
    if not runtime.ready:
        await websocket.send_text(ErrorEvent(code="SERVICE_LOADING", message="服务正在启动中").to_json())
        await websocket.close(code=1013)
        return

    session_id = websocket.query_params.get("session_id") or f"sess_{uuid.uuid4().hex[:12]}"

    old = _sessions.get(session_id)
    running_task = runtime.loop_tasks.get(session_id)
    has_running_task = running_task is not None and not running_task.done()

    if old and has_running_task:
        old.websocket = websocket
        session = old
    else:
        if old:
            old.stop_requested = True
            try:
                await old.send_event(TerminatedEvent(reason="新的连接已建立"))
            except Exception:
                pass
        if not runtime.session_store.session_exists(session_id):
            runtime.session_store.create_session(session_id)
        messages = runtime.session_store.load_messages(session_id)
        state = runtime.session_store.load_state(session_id) or {}
        session = await on_connect(
            websocket=websocket,
            session_id=session_id,
            messages=messages,
            reading_in_progress=state.get("reading_in_progress"),
        )

    runtime.active_sessions[session_id] = session

    history_msgs = runtime.session_store.load_messages(session_id)
    if history_msgs:
        history = [
            {"role": m.role, "content": m.content or ""}
            for m in history_msgs
            if m.role in ("user", "assistant")
        ]
        await websocket.send_text(
            json.dumps({"type": "session_history", "messages": history}, ensure_ascii=False)
        )

    try:
        while True:
            raw = await websocket.receive_text()
            payload = json.loads(raw)
            msg_type = payload.get("type")
            if msg_type == "message":
                await _start_agent_task(
                    runtime,
                    session,
                    payload.get("content", ""),
                    payload.get("paper_refs"),
                )
            elif msg_type == "stop":
                session.stop_requested = True
                await session.send_event(TerminatedEvent(reason="用户手动停止"))
            elif msg_type == "hil_response":
                await session.hil_queue.put(payload.get("action"))
            elif msg_type == "ask_user_response":
                await session.hil_queue.put(payload.get("content", ""))
            else:
                await session.send_event(ErrorEvent(code="UNKNOWN_MESSAGE", message=f"未知消息类型：{msg_type}"))
    except WebSocketDisconnect:
        session_obj = _sessions.get(session_id)
        if session_obj:
            session_obj.websocket = None
        runtime.active_sessions.pop(session_id, None)


async def _start_agent_task(
    runtime,
    session: Session,
    content: str,
    paper_refs: list[dict] | None = None,
) -> None:
    old_task = runtime.loop_tasks.get(session.session_id)
    if old_task and not old_task.done():
        session.stop_requested = True
        await session.send_event(TerminatedEvent(reason="新消息打断上一轮任务"))
        old_task.cancel()
    session.stop_requested = False
    task = asyncio.create_task(
        runtime.agent_loop.run(session, content, paper_refs=_normalize_paper_refs(paper_refs or []))
    )
    runtime.loop_tasks[session.session_id] = task


def _normalize_paper_refs(paper_refs: list[dict]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for item in paper_refs:
        if not isinstance(item, dict):
            continue
        paper_id = str(item.get("paper_id") or "").strip()
        filename = str(item.get("filename") or "").strip()
        if paper_id:
            normalized.append({"paper_id": paper_id, "filename": filename})
    return normalized[:8]


def _require_ready(runtime) -> None:
    if not runtime.ready:
        raise _error(503, "SERVICE_LOADING", "服务正在启动中")


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"error_code": code, "message": message})
