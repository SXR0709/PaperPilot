import { useCallback, useEffect, useRef, useState } from "react";

import { getWsBase } from "../api/client";
import type { PaperRef, WsConnectionState, WsEvent } from "../types";

interface UseWebSocketOptions {
  sessionId: string | null;
  onEvent: (event: WsEvent) => void;
}

interface UseWebSocketResult {
  connectionState: WsConnectionState;
  sendMessage: (content: string, paperRefs?: PaperRef[]) => boolean;
  stop: () => boolean;
  sendHilResponse: (action: "confirm" | "cancel") => boolean;
  sendAskUserResponse: (content: string) => boolean;
}

export function useWebSocket({
  sessionId,
  onEvent,
}: UseWebSocketOptions): UseWebSocketResult {
  const [connectionState, setConnectionState] =
    useState<WsConnectionState>("closed");
  const socketRef = useRef<WebSocket | null>(null);
  const onEventRef = useRef(onEvent);

  useEffect(() => {
    onEventRef.current = onEvent;
  }, [onEvent]);

  useEffect(() => {
    if (!sessionId) {
      setConnectionState("closed");
      return;
    }

    setConnectionState("connecting");
    const wsUrl = `${getWsBase()}/chat?session_id=${encodeURIComponent(
      sessionId,
    )}`;
    const socket = new WebSocket(wsUrl);
    socketRef.current = socket;

    socket.addEventListener("open", () => {
      setConnectionState("open");
    });

    socket.addEventListener("message", (message) => {
      try {
        onEventRef.current(JSON.parse(message.data) as WsEvent);
      } catch {
        onEventRef.current({
          type: "error",
          code: "BAD_EVENT",
          message: "收到无法解析的 WebSocket 事件",
        });
      }
    });

    socket.addEventListener("close", () => {
      if (socketRef.current === socket) {
        setConnectionState("closed");
      }
    });

    socket.addEventListener("error", () => {
      if (socketRef.current === socket) {
        setConnectionState("error");
      }
    });

    return () => {
      socket.close();
      if (socketRef.current === socket) {
        socketRef.current = null;
      }
    };
  }, [sessionId]);

  const sendPayload = useCallback((payload: unknown): boolean => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      return false;
    }
    socket.send(JSON.stringify(payload));
    return true;
  }, []);

  const sendMessage = useCallback(
    (content: string, paperRefs?: PaperRef[]) =>
      sendPayload({ type: "message", content, paper_refs: paperRefs ?? [] }),
    [sendPayload],
  );

  const stop = useCallback(
    () => sendPayload({ type: "stop" }),
    [sendPayload],
  );

  const sendHilResponse = useCallback(
    (action: "confirm" | "cancel") =>
      sendPayload({ type: "hil_response", action }),
    [sendPayload],
  );

  const sendAskUserResponse = useCallback(
    (content: string) => sendPayload({ type: "ask_user_response", content }),
    [sendPayload],
  );

  return {
    connectionState,
    sendMessage,
    stop,
    sendHilResponse,
    sendAskUserResponse,
  };
}
