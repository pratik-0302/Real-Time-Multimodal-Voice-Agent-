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

  constructor(
    sessionId: string,
    wsBaseUrl: string,
    handlers: VideoSocketHandlers = {}
  ) {
    this.sessionId = sessionId;
    this.wsBaseUrl = wsBaseUrl.replace(/\/$/, "");
    this.handlers = handlers;
  }

  connect(): Promise<void> {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(`${this.wsBaseUrl}/ws/video/${this.sessionId}`);
      ws.binaryType = "arraybuffer";

      ws.onopen = () => {
        this.ws = ws;
        this.handlers.onOpen?.();
        resolve();
      };

      ws.onerror = (err) => {
        this.handlers.onError?.(err);
        if (ws.readyState !== WebSocket.OPEN) {
          reject(err);
        }
      };

      ws.onclose = (ev) => {
        this.ws = null;
        this.handlers.onClose?.(ev);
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
    this.ws?.close();
    this.ws = null;
  }
}
