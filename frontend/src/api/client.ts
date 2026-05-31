import type { Paper, SessionMeta } from "../types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(status: number, message: string, detail: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let detail: unknown = undefined;
    try {
      detail = await response.json();
    } catch {
      detail = await response.text();
    }
    throw new ApiError(response.status, getErrorMessage(detail), detail);
  }
  return response.json() as Promise<T>;
}

function getErrorMessage(detail: unknown): string {
  if (
    detail &&
    typeof detail === "object" &&
    "detail" in detail &&
    detail.detail &&
    typeof detail.detail === "object" &&
    "message" in detail.detail
  ) {
    return String(detail.detail.message);
  }
  if (detail && typeof detail === "object" && "message" in detail) {
    return String(detail.message);
  }
  if (typeof detail === "string" && detail.length > 0) {
    return detail;
  }
  return "请求失败";
}

export function getWsBase(): string {
  const configured = import.meta.env.VITE_WS_BASE as string | undefined;
  if (configured) {
    return configured.replace(/\/$/, "");
  }
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}`;
}

export async function listSessions(): Promise<SessionMeta[]> {
  const payload = await requestJson<{ sessions: SessionMeta[] }>("/sessions");
  return payload.sessions;
}

export async function deleteSession(sessionId: string): Promise<void> {
  await requestJson(`/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
}

export async function listPapers(): Promise<Paper[]> {
  const payload = await requestJson<{ papers: Paper[] }>("/papers");
  return payload.papers;
}

export async function uploadPaper(file: File): Promise<Paper> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson<Paper>("/papers/upload", {
    method: "POST",
    body: formData,
  });
}

export async function deletePaper(paperId: string): Promise<void> {
  await requestJson(`/papers/${encodeURIComponent(paperId)}`, {
    method: "DELETE",
  });
}

export function previewUrl(paperId: string, page: number): string {
  const query = new URLSearchParams({ page: String(page) });
  return `${API_BASE}/papers/${encodeURIComponent(paperId)}/preview?${query}`;
}
