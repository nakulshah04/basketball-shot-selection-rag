import type { StreamPayload } from "../types";

interface WebSocketHandlers {
  onClose?: () => void;
  onError?: (message: string) => void;
  onMessage: (data: StreamPayload) => void;
  onOpen?: () => void;
}

const DEFAULT_WS_URL = "ws://127.0.0.1:8000/ws/realtime";

export function connectWebSocket({
  onClose,
  onError,
  onMessage,
  onOpen,
}: WebSocketHandlers) {
  const base = import.meta.env.VITE_WS_URL ?? DEFAULT_WS_URL;
  // ?mode=replay&game_id=... on the dashboard URL is passed through to the stream
  const params = new URLSearchParams(window.location.search);
  const url = new URL(base);
  for (const key of ["mode", "game_id"]) {
    const value = params.get(key);
    if (value) url.searchParams.set(key, value);
  }
  const ws = new WebSocket(url.toString());

  ws.onopen = () => {
    onOpen?.();
  };

  ws.onmessage = (event) => {
    try {
      onMessage(JSON.parse(event.data) as StreamPayload);
    } catch {
      onError?.("Received an unreadable realtime payload.");
    }
  };

  ws.onerror = () => {
    onError?.("Realtime connection error.");
  };

  ws.onclose = () => {
    onClose?.();
  };

  return ws;
}
