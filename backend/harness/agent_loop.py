"""ReAct agent loop skeleton."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)

from backend.config import MAX_STEPS
from backend.harness.context_manager import ContextManager
from backend.harness.events import (
    ErrorEvent,
    FinalAnswerEvent,
    TerminatedEvent,
    ThinkingEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)
from backend.harness.hooks import HookRegistry, HookTerminateError, default_hooks
from backend.harness.llm_adapter import ChatModel
from backend.harness.memory_state import MemoryState
from backend.harness.models import ChatResponse, Message, ToolCall, ToolResult, ToolSchema
from backend.harness.scheduler import Scheduler
from backend.harness.session import Session
from backend.harness import tool_runtime

QueryRewriter = Callable[
    [str, list[Message], list[Any], list[dict[str, str]] | None],
    Awaitable[str],
]
PapersProvider = Callable[[], list[Any]]


class AgentLoop:
    def __init__(
        self,
        llm: ChatModel,
        context_manager: ContextManager | None = None,
        scheduler: Scheduler | None = None,
        hooks: HookRegistry | None = None,
        memory_state: MemoryState | None = None,
        tools_provider: Callable[[], list[ToolSchema]] | None = None,
        papers_provider: PapersProvider | None = None,
        query_rewriter: QueryRewriter | None = None,
        max_steps: int = MAX_STEPS,
    ):
        self.llm = llm
        self.context_manager = context_manager or ContextManager()
        self.scheduler = scheduler or Scheduler()
        self.hooks = hooks or default_hooks
        self.memory_state = memory_state
        self.tools_provider = tools_provider or tool_runtime.get_all_schemas
        self.papers_provider = papers_provider or (lambda: [])
        self.query_rewriter = query_rewriter
        self.max_steps = max_steps

    async def run(
        self,
        session: Session,
        user_message: str,
        paper_refs: list[dict[str, str]] | None = None,
    ) -> None:
        try:
            paper_refs = paper_refs or []
            papers = self.papers_provider()
            rewritten = await self._rewrite(
                user_message,
                session.messages,
                papers,
                paper_refs,
            )
            user_msg = Message(role="user", content=rewritten)
            self._append(session, user_msg)

            first_turn_messages = list(session.messages)
            for _step in range(self.max_steps):
                if session.stop_requested:
                    await session.send_event(TerminatedEvent(reason="用户手动停止"))
                    return

                tools = self.tools_provider()
                assembled = await self.context_manager.assemble_context(
                    session=session,
                    rewritten_question=rewritten,
                    tools=tools,
                    papers=papers,
                    focused_papers=paper_refs,
                )
                await self.hooks.run(
                    "pre_llm_call", session=session, messages=assembled, tools=tools
                )

                content, tool_calls = await self._call_llm(assembled, tools, session)
                await self.hooks.run(
                    "post_llm_call",
                    session=session,
                    content=content,
                    tool_calls=tool_calls,
                )

                if tool_calls:
                    self._append(
                        session,
                        Message(
                            role="assistant",
                            content=content or None,
                            tool_calls=tool_calls,
                        ),
                    )
                    results = await self.scheduler.schedule(
                        tool_calls,
                        on_tool_start=lambda call: self._on_tool_start(session, call),
                        on_tool_end=lambda call, result: self._on_tool_end(
                            session, call, result
                        ),
                        hooks=self.hooks,
                        session=session,
                    )
                    for result in results:
                        self._append(session, result.to_message())
                    continue

                await session.send_event(FinalAnswerEvent(content=content))
                self._append(session, Message(role="assistant", content=content))
                if self.memory_state and len(first_turn_messages) <= 1:
                    await self.memory_state.auto_name_session(
                        session.session_id, session.messages
                    )
                return

            await session.send_event(TerminatedEvent(reason="达到最大步数"))
        except HookTerminateError as exc:
            reason = str(exc) or "Hook 终止"
            await session.send_event(TerminatedEvent(reason=reason))
        except Exception as exc:
            logger.exception("Agent loop crashed")
            await session.send_event(
                ErrorEvent(code="AGENT_ERROR", message=f"Agent 执行异常：{exc}")
            )

    async def _rewrite(
        self,
        question: str,
        history: list[Message],
        papers: list[Any],
        paper_refs: list[dict[str, str]] | None = None,
    ) -> str:
        if self.query_rewriter is None:
            return question
        rewritten = await self.query_rewriter(question, history, papers, paper_refs)
        return rewritten or question

    async def _call_llm(
        self,
        assembled: list[Message],
        tools: list[ToolSchema],
        session: Session,
    ) -> tuple[str, list[ToolCall]]:
        response = await self.llm.chat(assembled, tools=tools, stream=True)
        if isinstance(response, ChatResponse):
            return response.content or "", response.tool_calls or []

        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        async for chunk in response:
            if chunk.reasoning_content:
                await session.send_event(ThinkingEvent(content=chunk.reasoning_content))
            if chunk.content:
                content_parts.append(chunk.content)
            if chunk.tool_call:
                tool_calls.append(chunk.tool_call)
        return "".join(content_parts), tool_calls

    async def _on_tool_start(self, session: Session, tool_call: ToolCall) -> None:
        await session.send_event(
            ToolCallStartEvent(
                call_id=tool_call.id,
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
                depends_on=tool_call.arguments.get("depends_on", []),
            )
        )

    async def _on_tool_end(
        self, session: Session, tool_call: ToolCall, result: ToolResult
    ) -> None:
        status = "success" if result.__class__.__name__ == "ToolSuccess" else "failure"
        await session.send_event(
            ToolCallEndEvent(
                call_id=tool_call.id,
                status=status,
                result_summary=_result_summary(result),
            )
        )

    def _append(self, session: Session, message: Message) -> None:
        session.messages.append(message)
        if self.memory_state:
            self.memory_state.append_message(session.session_id, message)


def _result_summary(result: ToolResult) -> str:
    if hasattr(result, "content"):
        content = result.content
        return content[:120] + ("..." if len(content) > 120 else "")
    return f"{result.error_code}: {result.hint}"

