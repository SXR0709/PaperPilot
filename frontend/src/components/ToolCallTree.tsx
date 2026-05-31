import {
  CheckCircle2,
  CircleDashed,
  GitBranch,
  XCircle,
} from "lucide-react";

import type { ToolCallNode } from "../types";

interface ToolCallTreeProps {
  nodes: Map<string, ToolCallNode>;
}

export function ToolCallTree({ nodes }: ToolCallTreeProps) {
  if (nodes.size === 0) {
    return null;
  }

  const roots = getRoots(nodes);
  return (
    <section className="tool-tree" aria-label="工具调用树">
      <div className="tool-tree-title">
        <GitBranch size={16} />
        <span>工具调用</span>
      </div>
      <div className="tool-node-list">
        {roots.map((node) => (
          <ToolNode key={node.callId} node={node} nodes={nodes} depth={0} />
        ))}
      </div>
    </section>
  );
}

function ToolNode({
  node,
  nodes,
  depth,
}: {
  node: ToolCallNode;
  nodes: Map<string, ToolCallNode>;
  depth: number;
}) {
  return (
    <div className="tool-node-wrap">
      <details className="tool-node" open={depth < 2}>
        <summary style={{ paddingLeft: `${depth * 14}px` }}>
          <StatusIcon status={node.status} />
          <span className="tool-name">{node.toolName}</span>
          <span className="tool-call-id">{node.callId}</span>
        </summary>
        <div className="tool-node-body" style={{ marginLeft: `${depth * 14 + 24}px` }}>
          <pre>{JSON.stringify(node.arguments, null, 2)}</pre>
          {node.resultSummary ? (
            <p className={`tool-result ${node.status}`}>{node.resultSummary}</p>
          ) : null}
        </div>
      </details>
      {node.children
        .map((childId) => nodes.get(childId))
        .filter((child): child is ToolCallNode => Boolean(child))
        .map((child) => (
          <ToolNode
            key={child.callId}
            node={child}
            nodes={nodes}
            depth={depth + 1}
          />
        ))}
    </div>
  );
}

function StatusIcon({ status }: { status: ToolCallNode["status"] }) {
  if (status === "success") {
    return <CheckCircle2 className="status-icon ready" size={15} />;
  }
  if (status === "failure") {
    return <XCircle className="status-icon failed" size={15} />;
  }
  return <CircleDashed className="status-icon processing spin-slow" size={15} />;
}

function getRoots(nodes: Map<string, ToolCallNode>): ToolCallNode[] {
  const values = Array.from(nodes.values());
  const roots = values.filter(
    (node) =>
      node.dependsOn.length === 0 ||
      node.dependsOn.every((parentId) => !nodes.has(parentId)),
  );
  return roots.length > 0 ? roots : values;
}
