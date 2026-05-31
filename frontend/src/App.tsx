import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { PanelRightOpen } from "lucide-react";

import {
  ApiError,
  deletePaper,
  deleteSession,
  listPapers,
  listSessions,
  uploadPaper,
} from "./api/client";
import { ChatPanel } from "./components/ChatPanel";
import { HILDialog } from "./components/HILDialog";
import { PaperList } from "./components/PaperList";
import { PdfPreview } from "./components/PdfPreview";
import { SessionList } from "./components/SessionList";
import { useWebSocket } from "./hooks/useWebSocket";
import type {
  AskUserRequest,
  HILRequest,
  Paper,
  PaperRef,
  RenderMessage,
  SessionMeta,
  ToolCallNode,
  WsEvent,
} from "./types";

function makeSessionId() {
  return `sess_${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`;
}

function makeMessage(
  role: RenderMessage["role"],
  content: string,
): RenderMessage {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    createdAt: Date.now(),
  };
}

function makeOptimisticSession(sessionId: string, name = "新会话"): SessionMeta {
  const now = new Date().toISOString();
  return {
    session_id: sessionId,
    name,
    created_at: now,
    last_updated: now,
  };
}

function upsertSession(
  sessions: SessionMeta[],
  sessionId: string,
  name?: string,
): SessionMeta[] {
  const now = new Date().toISOString();
  const existing = sessions.find((session) => session.session_id === sessionId);
  const nextSession = existing
    ? {
        ...existing,
        name: shouldReplaceOptimisticName(existing.name) && name ? name : existing.name,
        last_updated: now,
      }
    : makeOptimisticSession(sessionId, name ?? "新会话");

  return [
    nextSession,
    ...sessions.filter((session) => session.session_id !== sessionId),
  ];
}

function shouldReplaceOptimisticName(name: string): boolean {
  return !name || name === "新会话" || name === "未命名会话";
}

function optimisticSessionName(content: string): string {
  const compact = content.replace(/\s+/g, " ").trim();
  return compact.slice(0, 20) || "新会话";
}

export default function App() {
  const [sessions, setSessions] = useState<SessionMeta[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null);
  const [papers, setPapers] = useState<Paper[]>([]);
  const [messages, setMessages] = useState<RenderMessage[]>([]);
  const [toolCallNodes, setToolCallNodes] = useState<
    Map<string, ToolCallNode>
  >(new Map());
  const [isAgentRunning, setIsAgentRunning] = useState(false);
  const [hilRequest, setHilRequest] = useState<HILRequest | null>(null);
  const [askUserRequest, setAskUserRequest] = useState<AskUserRequest | null>(
    null,
  );
  const [previewPaperId, setPreviewPaperId] = useState<string | null>(null);
  const [previewPage, setPreviewPage] = useState(1);
  const [isPreviewOpen, setIsPreviewOpen] = useState(true);
  const [isUploading, setIsUploading] = useState(false);
  const [loopWarning, setLoopWarning] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const hadToolEvents = useRef(false);

  const selectedPaper = useMemo(
    () => papers.find((paper) => paper.paper_id === previewPaperId) ?? null,
    [papers, previewPaperId],
  );

  const showToast = useCallback((content: string) => {
    setToast(content);
    window.setTimeout(() => setToast(null), 3600);
  }, []);

  const refreshSessions = useCallback(async () => {
    try {
      const next = await listSessions();
      setSessions(next);
      setCurrentSessionId((current) => current ?? next[0]?.session_id ?? makeSessionId());
    } catch (error) {
      showToast(errorMessage(error));
      setCurrentSessionId((current) => current ?? makeSessionId());
    }
  }, [showToast]);

  const refreshPapers = useCallback(async () => {
    try {
      const next = await listPapers();
      setPapers(next);
      setPreviewPaperId((current) => current ?? next[0]?.paper_id ?? null);
    } catch (error) {
      showToast(errorMessage(error));
    }
  }, [showToast]);

  useEffect(() => {
    void refreshSessions();
    void refreshPapers();
  }, [refreshPapers, refreshSessions]);

  const handleWsEvent = useCallback(
    (event: WsEvent) => {
      switch (event.type) {
        case "session_history":
          setMessages(
            event.messages.map((m) =>
              makeMessage(m.role as RenderMessage["role"], m.content),
            ),
          );
          break;
        case "thinking":
          setMessages((current) => {
            if (hadToolEvents.current) {
              hadToolEvents.current = false;
              return [...current, makeMessage("thinking", event.content)];
            }
            return appendThinking(current, event.content);
          });
          setIsAgentRunning(true);
          break;
        case "tool_call_start":
          hadToolEvents.current = true;
          setToolCallNodes((current) =>
            upsertToolStart(
              current,
              event.call_id,
              event.tool_name,
              event.arguments,
              event.depends_on ?? [],
            ),
          );
          setIsAgentRunning(true);
          break;
        case "tool_call_end":
          setToolCallNodes((current) =>
            upsertToolEnd(
              current,
              event.call_id,
              event.status,
              event.result_summary ?? "",
            ),
          );
          break;
        case "hil_request":
          setHilRequest({
            callId: event.call_id,
            toolName: event.tool_name,
            description: event.description,
          });
          break;
        case "ask_user_request":
          setAskUserRequest({
            callId: event.call_id,
            question: event.question,
          });
          break;
        case "final_answer":
          setMessages((current) => [
            ...current,
            makeMessage("assistant", event.content),
          ]);
          setIsAgentRunning(false);
          setLoopWarning(null);
          void refreshSessions();
          break;
        case "terminated":
          setMessages((current) => [
            ...current,
            makeMessage("system", event.reason),
          ]);
          setIsAgentRunning(false);
          setHilRequest(null);
          setAskUserRequest(null);
          void refreshSessions();
          break;
        case "loop_warning":
          setLoopWarning(event.message);
          break;
        case "paper_indexed":
          showToast(`索引完成：${event.filename}`);
          void refreshPapers();
          break;
        case "paper_index_failed":
          showToast(`索引失败：${event.filename}，${event.reason}`);
          void refreshPapers();
          break;
        case "error":
          showToast(`${event.code}: ${event.message}`);
          setMessages((current) => [
            ...current,
            makeMessage("system", event.message),
          ]);
          setIsAgentRunning(false);
          break;
      }
    },
    [refreshPapers, refreshSessions, showToast],
  );

  const ws = useWebSocket({
    sessionId: currentSessionId,
    onEvent: handleWsEvent,
  });

  function createSession() {
    const sessionId = makeSessionId();
    setCurrentSessionId(sessionId);
    setSessions((current) => upsertSession(current, sessionId));
    setMessages([]);
    setToolCallNodes(new Map());
    setHilRequest(null);
    setAskUserRequest(null);
    setLoopWarning(null);
  }

  async function removeSession(sessionId: string) {
    try {
      await deleteSession(sessionId);
      setSessions((current) =>
        current.filter((session) => session.session_id !== sessionId),
      );
      if (sessionId === currentSessionId) {
        createSession();
      }
    } catch (error) {
      showToast(errorMessage(error));
    }
  }

  async function handleUpload(file: File) {
    setIsUploading(true);
    try {
      const paper = await uploadPaper(file);
      showToast(`已上传：${paper.filename}`);
      await refreshPapers();
      setPreviewPaperId(paper.paper_id);
      setPreviewPage(1);
    } catch (error) {
      showToast(errorMessage(error));
    } finally {
      setIsUploading(false);
    }
  }

  async function removePaper(paperId: string) {
    try {
      await deletePaper(paperId);
      setPapers((current) => current.filter((paper) => paper.paper_id !== paperId));
      if (previewPaperId === paperId) {
        setPreviewPaperId(null);
      }
    } catch (error) {
      showToast(errorMessage(error));
    }
  }

  function sendMessage(content: string, displayContent?: string, paperRefs?: PaperRef[]) {
    if (currentSessionId) {
      setSessions((current) =>
        upsertSession(
          current,
          currentSessionId,
          optimisticSessionName(displayContent ?? content),
        ),
      );
    }
    hadToolEvents.current = false;
    setMessages((current) => [...current, makeMessage("user", displayContent ?? content)]);
    setToolCallNodes(new Map());
    setLoopWarning(null);
    setIsAgentRunning(true);
    if (!ws.sendMessage(content, paperRefs)) {
      setIsAgentRunning(false);
      showToast("WebSocket 未连接，消息没有发出");
    }
  }

  function stopAgent() {
    if (ws.stop()) {
      setIsAgentRunning(false);
    }
  }

  function confirmHil() {
    if (ws.sendHilResponse("confirm")) {
      setHilRequest(null);
    }
  }

  function cancelHil() {
    if (ws.sendHilResponse("cancel")) {
      setHilRequest(null);
    }
  }

  function submitAskUser(content: string) {
    if (ws.sendAskUserResponse(content)) {
      setAskUserRequest(null);
    }
  }

  return (
    <div className={`app-shell ${isPreviewOpen ? "" : "preview-closed"}`}>
      <aside className="left-rail">
        <SessionList
          sessions={sessions}
          currentSessionId={currentSessionId}
          onCreate={createSession}
          onDelete={removeSession}
          onRefresh={refreshSessions}
          onSelect={(sessionId) => {
            setCurrentSessionId(sessionId);
            setMessages([]);
            setToolCallNodes(new Map());
            setLoopWarning(null);
          }}
        />
        <PaperList
          papers={papers}
          selectedPaperId={previewPaperId}
          isUploading={isUploading}
          onDelete={removePaper}
          onRefresh={refreshPapers}
          onSelect={(paperId) => {
            setPreviewPaperId(paperId);
            setPreviewPage(1);
            setIsPreviewOpen(true);
          }}
          onUpload={handleUpload}
        />
      </aside>
      {!isPreviewOpen ? (
        <button
          className="preview-reopen"
          type="button"
          onClick={() => setIsPreviewOpen(true)}
          title="打开 PDF 预览"
        >
          <PanelRightOpen size={17} />
          <span>PDF</span>
        </button>
      ) : null}
      <ChatPanel
        sessionId={currentSessionId}
        messages={messages}
        toolCallNodes={toolCallNodes}
        isAgentRunning={isAgentRunning}
        hilRequest={hilRequest}
        askUserRequest={askUserRequest}
        connectionState={ws.connectionState}
        papers={papers}
        loopWarning={loopWarning}
        onAskUserSubmit={submitAskUser}
        onSend={sendMessage}
        onStop={stopAgent}
      />
      {isPreviewOpen ? (
        <PdfPreview
          paper={selectedPaper}
          page={previewPage}
          onClose={() => setIsPreviewOpen(false)}
          onPageChange={setPreviewPage}
        />
      ) : null}
      <HILDialog request={hilRequest} onCancel={cancelHil} onConfirm={confirmHil} />
      {toast ? <div className="toast">{toast}</div> : null}
    </div>
  );
}

function appendThinking(
  messages: RenderMessage[],
  content: string,
): RenderMessage[] {
  const last = messages[messages.length - 1];
  if (last?.role === "thinking") {
    return [
      ...messages.slice(0, -1),
      { ...last, content: `${last.content}${content}` },
    ];
  }
  return [...messages, makeMessage("thinking", content)];
}

function upsertToolStart(
  current: Map<string, ToolCallNode>,
  callId: string,
  toolName: string,
  args: Record<string, unknown>,
  dependsOn: string[],
): Map<string, ToolCallNode> {
  const next = new Map(current);
  const previous = next.get(callId);
  next.set(callId, {
    callId,
    toolName,
    arguments: args,
    dependsOn,
    status: previous?.status ?? "running",
    resultSummary: previous?.resultSummary,
    children: previous?.children ?? [],
  });
  for (const parentId of dependsOn) {
    const parent = next.get(parentId);
    if (parent && !parent.children.includes(callId)) {
      next.set(parentId, { ...parent, children: [...parent.children, callId] });
    }
  }
  return next;
}

function upsertToolEnd(
  current: Map<string, ToolCallNode>,
  callId: string,
  status: "success" | "failure",
  resultSummary: string,
): Map<string, ToolCallNode> {
  const next = new Map(current);
  const previous = next.get(callId);
  next.set(callId, {
    callId,
    toolName: previous?.toolName ?? "unknown_tool",
    arguments: previous?.arguments ?? {},
    dependsOn: previous?.dependsOn ?? [],
    status,
    resultSummary,
    children: previous?.children ?? [],
  });
  return next;
}

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return "操作失败";
}
