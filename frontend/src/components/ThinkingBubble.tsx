import { useState } from "react";

import { AlertTriangle, Brain, ChevronDown } from "lucide-react";

interface ThinkingBubbleProps {
  content: string;
  warning: string | null;
}

export function ThinkingBubble({ content, warning }: ThinkingBubbleProps) {
  const [collapsed, setCollapsed] = useState(false);

  if (!content && !warning) {
    return null;
  }

  return (
    <div className="thinking-bubble">
      <div
        className="thinking-title"
        role="button"
        tabIndex={0}
        onClick={() => setCollapsed((c) => !c)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") setCollapsed((c) => !c);
        }}
      >
        <Brain size={16} />
        <span>思考过程</span>
        <ChevronDown
          size={14}
          className={`thinking-chevron${collapsed ? " collapsed" : ""}`}
        />
      </div>
      {!collapsed && warning ? (
        <div className="warning-strip">
          <AlertTriangle size={15} />
          <span>{warning}</span>
        </div>
      ) : null}
      {!collapsed && content ? <pre>{content}</pre> : null}
    </div>
  );
}
