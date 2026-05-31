import {
  CircleStop,
  Loader2,
  Paperclip,
  Plug,
  SendHorizontal,
  X,
  Wifi,
  WifiOff,
} from "lucide-react";
import {
  ChangeEvent,
  FormEvent,
  KeyboardEvent,
  useMemo,
  useRef,
  useState,
} from "react";
import Markdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import "katex/dist/katex.min.css";

import type {
  AskUserRequest,
  HILRequest,
  Paper,
  PaperRef,
  RenderMessage,
  ToolCallNode,
  WsConnectionState,
} from "../types";
import { AskUserInput } from "./AskUserInput";
import { ThinkingBubble } from "./ThinkingBubble";
import { ToolCallTree } from "./ToolCallTree";

const QUICK_START_QUESTIONS = [
  "你能帮我做什么？",
  "查看当前工作区论文的信息",
  "帮我总结一下这篇论文",
  "按主题整理当前所有工作区的论文",
];

interface ChatPanelProps {
  sessionId: string | null;
  messages: RenderMessage[];
  toolCallNodes: Map<string, ToolCallNode>;
  isAgentRunning: boolean;
  hilRequest: HILRequest | null;
  askUserRequest: AskUserRequest | null;
  connectionState: WsConnectionState;
  papers: Paper[];
  loopWarning: string | null;
  onSend: (content: string, displayContent?: string, paperRefs?: PaperRef[]) => void;
  onStop: () => void;
  onAskUserSubmit: (content: string) => void;
}

export function ChatPanel({
  sessionId,
  messages,
  toolCallNodes,
  isAgentRunning,
  hilRequest,
  askUserRequest,
  connectionState,
  papers,
  loopWarning,
  onSend,
  onStop,
  onAskUserSubmit,
}: ChatPanelProps) {
  const [value, setValue] = useState("");
  const [attachedPaperIds, setAttachedPaperIds] = useState<string[]>([]);
  const [mentionQuery, setMentionQuery] = useState<string | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  const turns = useMemo(() => {
    const result: Array<{
      userMsg: RenderMessage;
      thinkingBlocks: string[];
      assistantMsg: RenderMessage | null;
      systemMsgs: RenderMessage[];
    }> = [];
    let current: (typeof result)[number] | null = null;

    for (const msg of messages) {
      if (msg.role === "user") {
        if (current) result.push(current);
        current = {
          userMsg: msg,
          thinkingBlocks: [],
          assistantMsg: null,
          systemMsgs: [],
        };
      } else if (current) {
        if (msg.role === "thinking") {
          current.thinkingBlocks.push(msg.content);
        } else if (msg.role === "assistant") {
          current.assistantMsg = msg;
        } else {
          current.systemMsgs.push(msg);
        }
      }
    }
    if (current) result.push(current);
    return result;
  }, [messages]);

  const attachedPapers = useMemo(
    () =>
      attachedPaperIds
        .map((paperId) => papers.find((paper) => paper.paper_id === paperId))
        .filter((paper): paper is Paper => Boolean(paper)),
    [attachedPaperIds, papers],
  );

  const mentionOptions = useMemo(() => {
    if (mentionQuery === null) {
      return [];
    }
    const query = mentionQuery.trim().toLowerCase();
    return papers
      .filter((paper) => paper.status === "ready")
      .filter((paper) => !attachedPaperIds.includes(paper.paper_id))
      .filter((paper) => {
        if (!query) return true;
        return (
          paper.filename.toLowerCase().includes(query) ||
          paper.paper_id.toLowerCase().includes(query)
        );
      })
      .slice(0, 6);
  }, [attachedPaperIds, mentionQuery, papers]);

  function doSend() {
    const trimmed = value.trim();
    if (!trimmed) return;

    const paperRefs = buildPaperRefs(attachedPapers);
    onSend(trimmed, trimmed, paperRefs);
    setValue("");
    setAttachedPaperIds([]);
    setMentionQuery(null);
    inputRef.current?.focus();
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    doSend();
  }

  function handleInputChange(event: ChangeEvent<HTMLTextAreaElement>) {
    setValue(event.target.value);
    updateMentionQuery(event.target.value, event.target.selectionStart);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Escape" && mentionQuery !== null) {
      event.preventDefault();
      setMentionQuery(null);
      return;
    }
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      mentionQuery !== null &&
      mentionOptions[0]
    ) {
      event.preventDefault();
      attachPaper(mentionOptions[0]);
      return;
    }
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      doSend();
    }
  }

  function updateMentionQuery(text: string, cursor: number) {
    const beforeCursor = text.slice(0, cursor);
    const match = beforeCursor.match(/(?:^|\s)@([^\s@]*)$/);
    setMentionQuery(match ? match[1] : null);
  }

  function attachPaper(paper: Paper) {
    setAttachedPaperIds((current) =>
      current.includes(paper.paper_id) ? current : [...current, paper.paper_id],
    );
    removeActiveMentionToken();
    setMentionQuery(null);
    window.requestAnimationFrame(() => inputRef.current?.focus());
  }

  function removeActiveMentionToken() {
    const textarea = inputRef.current;
    if (!textarea) return;

    const cursor = textarea.selectionStart;
    const beforeCursor = value.slice(0, cursor);
    const afterCursor = value.slice(cursor);
    const atIndex = beforeCursor.lastIndexOf("@");
    if (atIndex < 0) return;

    const prefix = beforeCursor.slice(0, atIndex).replace(/[ \t]+$/, "");
    const suffix = afterCursor.replace(/^[ \t]+/, "");
    const spacer = prefix && suffix ? " " : "";
    setValue(`${prefix}${spacer}${suffix}`);
  }

  function detachPaper(paperId: string) {
    setAttachedPaperIds((current) => current.filter((id) => id !== paperId));
  }

  return (
    <main className="chat-panel" aria-label="Agent 对话">
      <header className="chat-header">
        <div>
          <h1>论文分析 Agent</h1>
          <p>{sessionId ?? "未连接会话"}</p>
        </div>
        <ConnectionBadge state={connectionState} />
      </header>

      <div className={`message-stream ${turns.length === 0 ? "empty" : ""}`}>
        {turns.length === 0 ? (
          <div className="welcome-block">
            <h2>论文分析 Agent</h2>
            <p>上传论文后，试试以下问题：</p>
            <div className="example-bubbles">
              {QUICK_START_QUESTIONS.map((q) => (
                <button
                  key={q}
                  className="example-bubble"
                  type="button"
                  disabled={connectionState !== "open"}
                  onClick={() => onSend(q)}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : null}

        {turns.map((turn, idx) => {
          const isLastTurn = idx === turns.length - 1;
          return (
            <div key={turn.userMsg.id} className="turn-group">
              <article className="message user">
                <span>你</span>
                <p>{turn.userMsg.content}</p>
              </article>

              {turn.thinkingBlocks.map((content, i) => (
                <ThinkingBubble
                  key={`${turn.userMsg.id}-t-${i}`}
                  content={content}
                  warning={
                    isLastTurn && i === turn.thinkingBlocks.length - 1
                      ? loopWarning
                      : null
                  }
                />
              ))}

              {isLastTurn && <ToolCallTree nodes={toolCallNodes} />}

              {turn.assistantMsg && (
                <article className="message assistant">
                  <span>Agent</span>
                  <Markdown
                    remarkPlugins={[remarkGfm, remarkMath]}
                    rehypePlugins={[rehypeKatex]}
                    components={{
                      table: ({ children, ...props }) => (
                        <div className="markdown-table-wrapper">
                          <table {...props}>{children}</table>
                        </div>
                      ),
                    }}
                  >
                    {normalizeAssistantMarkdown(turn.assistantMsg.content)}
                  </Markdown>
                </article>
              )}

              {turn.systemMsgs.map((msg) => (
                <article className="message system" key={msg.id}>
                  <span>系统</span>
                  <p>{msg.content}</p>
                </article>
              ))}
            </div>
          );
        })}

        <AskUserInput request={askUserRequest} onSubmit={onAskUserSubmit} />
      </div>

      <form className="input-bar" onSubmit={handleSubmit}>
        <div className="composer-main">
          {attachedPapers.length > 0 ? (
            <div className="paper-chips" aria-label="指定论文">
              {attachedPapers.map((paper) => (
                <button
                  className="paper-chip"
                  key={paper.paper_id}
                  type="button"
                  title={paper.filename}
                  onClick={() => detachPaper(paper.paper_id)}
                >
                  <Paperclip size={14} />
                  <span>{paper.filename}</span>
                  <X size={13} />
                </button>
              ))}
            </div>
          ) : null}
          <div className="composer-input-wrap">
            <textarea
              ref={inputRef}
              disabled={
                connectionState !== "open" ||
                Boolean(hilRequest) ||
                Boolean(askUserRequest)
              }
              value={value}
              rows={3}
              onChange={handleInputChange}
              onKeyDown={handleKeyDown}
              onSelect={(event) =>
                updateMentionQuery(
                  event.currentTarget.value,
                  event.currentTarget.selectionStart,
                )
              }
              placeholder={
                connectionState === "open"
                  ? "输入问题，或用 @ 指定论文"
                  : "等待 WebSocket 连接"
              }
            />
            {mentionQuery !== null ? (
              <div className="paper-mention-menu">
                {mentionOptions.length > 0 ? (
                  mentionOptions.map((paper) => (
                    <button
                      key={paper.paper_id}
                      type="button"
                      title={paper.filename}
                      onMouseDown={(event) => event.preventDefault()}
                      onClick={() => attachPaper(paper)}
                    >
                      <Paperclip size={14} />
                      <span>
                        <strong>{paper.filename}</strong>
                        <small>{paper.paper_id}</small>
                      </span>
                    </button>
                  ))
                ) : (
                  <div className="paper-mention-empty">没有可选论文</div>
                )}
              </div>
            ) : null}
          </div>
        </div>
        <div className="input-actions">
          <button
            className="icon-button danger"
            type="button"
            disabled={!isAgentRunning}
            onClick={onStop}
            title="停止当前任务"
          >
            <CircleStop size={17} />
          </button>
          <button
            className="icon-button primary"
            type="submit"
            disabled={
              connectionState !== "open" ||
              isAgentRunning ||
              Boolean(hilRequest) ||
              Boolean(askUserRequest)
            }
            title="发送问题"
          >
            {isAgentRunning ? (
              <Loader2 className="spin" size={17} />
            ) : (
              <SendHorizontal size={17} />
            )}
          </button>
        </div>
      </form>
    </main>
  );
}

function buildPaperRefs(papers: Paper[]): PaperRef[] {
  return papers.map((paper) => ({
    paper_id: paper.paper_id,
    filename: paper.filename,
  }));
}

function normalizeAssistantMarkdown(content: string): string {
  return normalizeMathDelimiters(normalizeInlineTables(content));
}

function normalizeInlineTables(content: string): string {
  return content
    .split("\n")
    .map((line) => {
      if (!/\|\s*:?-{3,}:?\s*\|/.test(line)) {
        return line;
      }

      const firstPipeIndex = line.indexOf("|");
      const prefix =
        firstPipeIndex > 0 ? `${line.slice(0, firstPipeIndex).trimEnd()}\n\n` : "";
      const table = line
        .slice(Math.max(firstPipeIndex, 0))
        .replace(/\|\s+(?=\|)/g, "|\n");
      return `${prefix}${table}`;
    })
    .join("\n");
}

function normalizeMathDelimiters(content: string): string {
  return content
    .replace(/\\\[((?:.|\n)*?)\\\]/g, (_match, math) => `\n\n$$\n${math.trim()}\n$$\n\n`)
    .replace(/\\\(((?:.|\n)*?)\\\)/g, (_match, math) => `$${math.trim()}$`)
    .replace(
      /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?)\}((?:.|\n)*?)\\end\{\1\}/g,
      (_match, env, math) => `\n\n$$\n\\begin{${env}}${math}\\end{${env}}\n$$\n\n`,
    );
}

function ConnectionBadge({ state }: { state: WsConnectionState }) {
  const label =
    state === "open"
      ? "已连接"
      : state === "connecting"
        ? "连接中"
        : state === "error"
          ? "连接异常"
          : "未连接";
  const Icon = state === "open" ? Wifi : state === "connecting" ? Plug : WifiOff;
  return (
    <div className={`connection-badge ${state}`}>
      <Icon size={15} />
      <span>{label}</span>
    </div>
  );
}
