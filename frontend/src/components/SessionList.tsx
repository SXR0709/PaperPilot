import { MessageSquare, Plus, RefreshCw, Trash2 } from "lucide-react";

import type { SessionMeta } from "../types";

interface SessionListProps {
  sessions: SessionMeta[];
  currentSessionId: string | null;
  onSelect: (sessionId: string) => void;
  onCreate: () => void;
  onDelete: (sessionId: string) => void;
  onRefresh: () => void;
}

export function SessionList({
  sessions,
  currentSessionId,
  onSelect,
  onCreate,
  onDelete,
  onRefresh,
}: SessionListProps) {
  return (
    <section className="panel-block session-block" aria-label="会话列表">
      <div className="block-header">
        <h2>会话</h2>
        <div className="header-actions">
          <button className="icon-button" type="button" onClick={onRefresh} title="刷新会话">
            <RefreshCw size={16} />
          </button>
          <button className="icon-button primary" type="button" onClick={onCreate} title="新建会话">
            <Plus size={16} />
          </button>
        </div>
      </div>
      <div className="scroll-list">
        {sessions.length === 0 ? (
          <div className="empty-compact">暂无历史会话</div>
        ) : (
          sessions.map((session) => (
            <div
              className={`list-row ${
                session.session_id === currentSessionId ? "selected" : ""
              }`}
              key={session.session_id}
            >
              <button
                className="row-main"
                type="button"
                onClick={() => onSelect(session.session_id)}
                title={session.session_id}
              >
                <MessageSquare size={16} />
                <span>
                  <strong>{session.name || "未命名会话"}</strong>
                  <small>{formatDate(session.last_updated)}</small>
                </span>
              </button>
              <button
                className="icon-button danger"
                type="button"
                onClick={() => onDelete(session.session_id)}
                title="删除会话"
              >
                <Trash2 size={15} />
              </button>
            </div>
          ))
        )}
      </div>
    </section>
  );
}

function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value || "-";
  }
  return date.toLocaleString(undefined, {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}
