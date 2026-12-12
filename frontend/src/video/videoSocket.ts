/**
 * Dedicated WebSocket client for encoded webcam frames (/ws/video/{session_id}).
 */

import { createVideoPacket, EncodedVideoFrame } from "./frameEncoder";

export interface VideoSocketHandlers {
  onOpen?: () => void;
  onClose?: (event: CloseEvent) => void;
  onError?: (event: Event) => void;
}

export class VideoSocketClient {
  private ws: WebSocket | null = null;
  private readonly sessionId: string;
  private readonly wsBaseUrl: string;
  private readonly handlers: VideoSocketHandlers;

  private readonly authToken?: string;

  constructor(
    sessionId: string,
    wsBaseUrl: string,
    handlers: VideoSocketHandlers = {},
    authToken?: string
  ) {
    this.sessionId = sessionId;
    this.wsBaseUrl = wsBaseUrl.replace(/\/$/, "");
    this.handlers = handlers;
    this.authToken = authToken;
  }

  connect(): Promise<void> {
    return new Promise((resolve, reject) => {
      let settled = false;
      const tokenParam = this.authToken
        ? `?token=${encodeURIComponent(this.authToken)}`
        : "";
      const ws = new WebSocket(`${this.wsBaseUrl}/ws/video/${this.sessionId}${tokenParam}`);
      ws.binaryType = "arraybuffer";

      ws.onopen = () => {
        settled = true;
        this.ws = ws;
        this.handlers.onOpen?.();
        resolve();
      };

      ws.onerror = (err) => {
        this.handlers.onError?.(err);
        if (!settled && ws.readyState !== WebSocket.OPEN) {
          settled = true;
          reject(err);
        }
      };

      ws.onclose = (ev) => {
        this.ws = null;
        this.handlers.onClose?.(ev);
        if (!settled) {
          settled = true;
          reject(new Error(`Video WebSocket closed before open (code=${ev.code})`));
        }
      };
    });
  }

  sendFrame(frame: EncodedVideoFrame): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    this.ws.send(createVideoPacket(frame));
    return true;
  }

  close(): void {
    const sock = this.ws;
    this.ws = null;
    if (sock) {
      sock.onopen = null;
      sock.onmessage = null;
      sock.onerror = null;
      sock.onclose = null;
      sock.close();
    }
  }
}
