/**
 * Dedicated binary WebSocket client for audio chunks and speech/playback control events.
 */

import type { AudioChunkEvent } from "./audioCapture.ts";
import { createAudioPacket } from "./audioPacket.ts";
import { PlaybackStateController } from "../playback/playbackState.ts";

export type AudioServerEvent =
  | {
      type: "speech_start";
      session_id: string;
      timestamp_us: number;
      preroll_frames: number;
    }
  | {
      type: "speech_end";
      session_id: string;
      timestamp_us: number;
      reason: string;
    }
  | {
      type: "short_utterance_rejected";
      session_id: string;
      timestamp_us?: number;
      duration_ms?: number;
    }
  | {
      type: "barge_in";
      session_id: string;
      turn_id: string | null;
      timestamp_us: number;
    }
  | {
      type: "stop_playback";
      session_id: string;
      turn_id: string;
      reason: string;
      timestamp_us?: number;
    }
  | {
      type: "audio_overflow";
      session_id: string;
      sequence: number;
      timestamp_us: number;
    }
  | {
      type: "session_error";
      session_id: string;
      error: string;
    }
  | {
      type: "inference_started";
      session_id: string;
      turn_id: string;
      turn_seq: number;
      request_id: string;
      utterance_id: number;
      last_voiced_timestamp_us: number;
      selected_frames: number;
      visual_payload_bytes: number;
    }
  | {
      type: "vlm_text_delta";
      session_id: string;
      turn_id: string;
      turn_seq: number;
      request_id: string;
      delta: string;
      seq: number;
    }
  | {
      type: "vlm_completed";
      session_id: string;
      turn_id: string;
      turn_seq: number;
      request_id: string;
      text: string;
    }
  | {
      type: "tts_started";
      session_id: string;
      turn_id: string;
      turn_seq: number;
      request_id: string;
      encoding: string;
      sample_rate: number;
      channels: number;
    }
  | {
      type: "tts_completed";
      session_id: string;
      turn_id: string;
      turn_seq: number;
      request_id: string;
      total_chunks: number;
    }
  | {
      type: "inference_cancelled";
      session_id: string;
      turn_id: string;
      turn_seq: number;
      request_id: string;
      reason: string;
    }
  | {
      type: "asr_partial";
      session_id: string;
      stream_id: string;
      text: string;
      seq: number;
      is_final: boolean;
    }
  | {
      type: "asr_final";
      session_id: string;
      turn_id: string;
      turn_seq: number;
      text: string;
      is_final: boolean;
    }
  | {
      type: "inference_error";
      session_id: string;
      turn_id: string;
      turn_seq: number;
      request_id: string;
      stage: string;
      error_code?: string;
      recoverable?: boolean;
      retry_after_s?: number;
      error: string;
    };

export interface AudioSocketHandlers {
  onOpen?: () => void;
  onClose?: (event: CloseEvent) => void;
  onError?: (event: Event) => void;
  onServerEvent?: (event: AudioServerEvent) => void;
  onBinaryAudio?: (buffer: ArrayBuffer) => void;
}

export class AudioSocketClient {
  private ws: WebSocket | null = null;
  private readonly sessionId: string;
  private readonly wsBaseUrl: string;
  private readonly playback: PlaybackStateController;
  private readonly handlers: AudioSocketHandlers;
  private readonly authToken?: string;

  constructor(
    sessionId: string,
    wsBaseUrl: string,
    playback: PlaybackStateController,
    handlers: AudioSocketHandlers = {},
    authToken?: string
  ) {
    this.sessionId = sessionId;
    this.wsBaseUrl = wsBaseUrl.replace(/\/$/, "");
    this.playback = playback;
    this.handlers = handlers;
    this.authToken = authToken;
  }

  connect(): Promise<void> {
    return new Promise((resolve, reject) => {
      let settled = false;
      const tokenParam = this.authToken
        ? `&token=${encodeURIComponent(this.authToken)}`
        : "";
      const ws = new WebSocket(
        `${this.wsBaseUrl}/ws/audio/${this.sessionId}?inference=1${tokenParam}`
      );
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
          reject(new Error(`Audio WebSocket closed before open (code=${ev.code})`));
        }
      };

      ws.onmessage = (msg: MessageEvent<string | ArrayBuffer>) => {
        if (msg.data instanceof ArrayBuffer) {
          this.handlers.onBinaryAudio?.(msg.data);
          return;
        }
        if (typeof msg.data !== "string") {
          return;
        }
        try {
          const event = JSON.parse(msg.data) as AudioServerEvent;
          if (event.type === "stop_playback") {
            this.playback.stopAndFlush(event.turn_id);
          }
          this.handlers.onServerEvent?.(event);
        } catch {
          // Ignore malformed server JSON.
        }
      };
    });
  }

  sendAudioChunk(chunk: AudioChunkEvent): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    const packet = createAudioPacket(
      chunk.sequence,
      chunk.timestampUs,
      chunk.pcmData
    );
    this.ws.send(packet);
    return true;
  }

  notifyPlaybackStarted(turnId: string): void {
    if (!this.playback.isTurnValid(turnId)) {
      return;
    }
    this.playback.markStarted(turnId);
    this.sendJson({
      type: "playback_started",
      session_id: this.sessionId,
      turn_id: turnId,
    });
  }

  notifyPlaybackEnded(turnId: string): void {
    this.playback.markEnded(turnId);
    this.sendJson({
      type: "playback_ended",
      session_id: this.sessionId,
      turn_id: turnId,
    });
  }

  notifyCameraState(enabled: boolean): void {
    this.sendJson({
      type: "camera_state",
      session_id: this.sessionId,
      enabled,
    });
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

  private sendJson(payload: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }
}
