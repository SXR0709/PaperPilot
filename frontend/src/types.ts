export interface SessionMeta {
  session_id: string;
  name: string;
  created_at: string;
  last_updated: string;
}

export type PaperStatus = "processing" | "ready" | "failed" | string;

export interface Paper {
  paper_id: string;
  filename: string;
  file_path?: string;
  upload_time: string;
  size_kb: number | null;
  status: PaperStatus;
  fail_reason?: string | null;
  indexed: boolean;
}

export interface PaperRef {
  paper_id: string;
  filename: string;
}

export type RenderRole = "user" | "assistant" | "thinking" | "system";

export interface RenderMessage {
  id: string;
  role: RenderRole;
  content: string;
  createdAt: number;
}

export type ToolStatus = "running" | "success" | "failure";

export interface ToolCallNode {
  callId: string;
  toolName: string;
  arguments: Record<string, unknown>;
  dependsOn: string[];
  status: ToolStatus;
  resultSummary?: string;
  children: string[];
}

export interface HILRequest {
  callId: string;
  toolName: string;
  description: string;
}

export interface AskUserRequest {
  callId: string;
  question: string;
}

export type WsConnectionState = "connecting" | "open" | "closed" | "error";

export type WsEvent =
  | { type: "thinking"; content: string }
  | {
      type: "tool_call_start";
      call_id: string;
      tool_name: string;
      arguments: Record<string, unknown>;
      depends_on?: string[];
    }
  | {
      type: "tool_call_end";
      call_id: string;
      status: "success" | "failure";
      result_summary?: string;
    }
  | {
      type: "hil_request";
      call_id: string;
      tool_name: string;
      description: string;
    }
  | { type: "ask_user_request"; call_id: string; question: string }
  | { type: "final_answer"; content: string }
  | { type: "terminated"; reason: string }
  | { type: "loop_warning"; message: string }
  | { type: "paper_indexed"; paper_id: string; filename: string }
  | {
      type: "paper_index_failed";
      paper_id: string;
      filename: string;
      reason: string;
    }
  | { type: "session_history"; messages: Array<{ role: "user" | "assistant"; content: string }> }
  | { type: "error"; code: string; message: string };
