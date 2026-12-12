/**
 * Pure UI state helpers, status mapping, and conversation transcript reducer
 * for the voice-first frontend.
 */

import type { AudioServerEvent } from "../audio/audioSocket";

export type AgentUiStatus =
  | "idle"
  | "listening"
  | "transcribing"
  | "thinking"
  | "speaking"
  | "interrupted"
  | "rate_limited"
  | "connection_lost"
  | "session_failed";

export type ConnectionStatus =
  | "disconnected"
  | "connecting"
  | "connected"
  | "reconnecting"
  | "error";

export type CameraStatus =
  | "off"
  | "requesting"
  | "active"
  | "denied"
  | "unavailable";

export type VisualContextFreshness =
  | "fresh"
  | "refreshing"
  | "expired"
  | "unavailable";

export interface StatusDisplayInfo {
  label: string;
  hint: string;
  waveformActive: boolean;
}

export const STATUS_DISPLAY_MAP: Record<AgentUiStatus, StatusDisplayInfo> = {
  idle: {
    label: "Ready to talk",
    hint: "Start a session to speak naturally with your assistant.",
    waveformActive: false,
  },
  listening: {
    label: "Listening...",
    hint: "Speak naturally — you can interrupt at any time.",
    waveformActive: true,
  },
  transcribing: {
    label: "Understanding your words...",
    hint: "Streaming speech recognition in progress.",
    waveformActive: true,
  },
  thinking: {
    label: "Thinking...",
    hint: "Preparing a response from your voice and camera context.",
    waveformActive: true,
  },
  speaking: {
    label: "Speaking...",
    hint: "Speak anytime to interrupt playback immediately.",
    waveformActive: true,
  },
  interrupted: {
    label: "Interrupted",
    hint: "Response stopped. Listening for your next words.",
    waveformActive: false,
  },
  rate_limited: {
    label: "Service temporarily busy",
    hint: "Please wait a moment before speaking again.",
    waveformActive: false,
  },
  connection_lost: {
    label: "Connection lost",
    hint: "Reconnect to start a new voice session.",
    waveformActive: false,
  },
  session_failed: {
    label: "Session could not continue",
    hint: "Restart the session to continue.",
    waveformActive: false,
  },
};

export interface ConversationMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  status: "partial" | "streaming" | "final" | "cancelled";
  turnId?: string;
  streamId?: string;
  timestampMs: number;
}

export interface SessionMetricsSnapshot {
  ttfabMs: number | null;
  ttfasMs: number | null;
  estAudibleMs: number | null;
  asrFinalizationMs: number | null;
  llmTtftMs: number | null;
  pipelineMode: string | null;
}

export function createEmptyMetricsSnapshot(): SessionMetricsSnapshot {
  return {
    ttfabMs: null,
    ttfasMs: null,
    estAudibleMs: null,
    asrFinalizationMs: null,
    llmTtftMs: null,
    pipelineMode: null,
  };
}

export function formatSessionIdShort(sessionId: string | null): string {
  if (!sessionId) {
    return "—";
  }
  return sessionId.length > 8 ? `${sessionId.slice(0, 8)}…` : sessionId;
}

export function formatLatencyMs(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "—";
  }
  return `${value.toFixed(1)} ms`;
}

export function formatConnectionLabel(status: ConnectionStatus): string {
  switch (status) {
    case "connected":
      return "Connected";
    case "connecting":
      return "Connecting…";
    case "reconnecting":
      return "Reconnecting…";
    case "error":
      return "Connection error";
    case "disconnected":
    default:
      return "Disconnected";
  }
}

export function formatVisualFreshnessLabel(freshness: VisualContextFreshness): string {
  switch (freshness) {
    case "fresh":
      return "Context fresh";
    case "refreshing":
      return "Context updating";
    case "expired":
      return "Context expired";
    case "unavailable":
    default:
      return "Context unavailable";
  }
}

/**
 * Updates the conversation transcript cleanly without duplicating partial/final ASR
 * utterances or streaming VLM responses.
 */
export function reduceConversationMessages(
  messages: ConversationMessage[],
  event: AudioServerEvent,
  nowMs: number = Date.now()
): ConversationMessage[] {
  if (event.type === "asr_partial") {
    const text = event.text.trim();
    if (!text) {
      return messages;
    }
    const existingPartialIdx = messages.findIndex(
      (m) => m.role === "user" && m.status === "partial"
    );
    if (existingPartialIdx >= 0) {
      const updated = [...messages];
      updated[existingPartialIdx] = {
        ...updated[existingPartialIdx],
        text,
        streamId: event.stream_id,
      };
      return updated;
    }
    return [
      ...messages,
      {
        id: `user-partial-${event.stream_id}-${nowMs}`,
        role: "user",
        text,
        status: "partial",
        streamId: event.stream_id,
        timestampMs: nowMs,
      },
    ];
  }

  if (event.type === "asr_final") {
    const text = event.text.trim();
    const existingByTurnIdx = messages.findIndex(
      (m) => m.role === "user" && m.turnId === event.turn_id
    );
    if (existingByTurnIdx >= 0) {
      if (!text) {
        return messages;
      }
      const updated = [...messages];
      updated[existingByTurnIdx] = {
        ...updated[existingByTurnIdx],
        text,
        status: "final",
      };
      return updated;
    }

    const partialIdx = messages.findIndex(
      (m) => m.role === "user" && m.status === "partial"
    );
    if (partialIdx >= 0) {
      if (!text) {
        return messages.filter((_, idx) => idx !== partialIdx);
      }
      const updated = [...messages];
      updated[partialIdx] = {
        ...updated[partialIdx],
        id: `user-${event.turn_id}`,
        text,
        status: "final",
        turnId: event.turn_id,
      };
      return updated;
    }

    if (!text) {
      return messages;
    }
    return [
      ...messages,
      {
        id: `user-${event.turn_id}`,
        role: "user",
        text,
        status: "final",
        turnId: event.turn_id,
        timestampMs: nowMs,
      },
    ];
  }

  if (event.type === "vlm_text_delta") {
    if (!event.delta) {
      return messages;
    }
    const existingIdx = messages.findIndex(
      (m) => m.role === "assistant" && m.turnId === event.turn_id
    );
    if (existingIdx >= 0) {
      const current = messages[existingIdx];
      if (current.status === "final" || current.status === "cancelled") {
        return messages;
      }
      const updated = [...messages];
      updated[existingIdx] = {
        ...current,
        text: `${current.text}${event.delta}`,
      };
      return updated;
    }
    return [
      ...messages,
      {
        id: `assistant-${event.turn_id}`,
        role: "assistant",
        text: event.delta,
        status: "streaming",
        turnId: event.turn_id,
        timestampMs: nowMs,
      },
    ];
  }

  if (event.type === "vlm_completed") {
    const text = event.text.trim();
    const existingIdx = messages.findIndex(
      (m) => m.role === "assistant" && m.turnId === event.turn_id
    );
    if (existingIdx >= 0) {
      if (messages[existingIdx].status === "cancelled") {
        return messages;
      }
      const updated = [...messages];
      updated[existingIdx] = {
        ...updated[existingIdx],
        text: text || updated[existingIdx].text,
        status: "final",
      };
      return updated;
    }
    if (!text) {
      return messages;
    }
    return [
      ...messages,
      {
        id: `assistant-${event.turn_id}`,
        role: "assistant",
        text,
        status: "final",
        turnId: event.turn_id,
        timestampMs: nowMs,
      },
    ];
  }

  if (event.type === "inference_cancelled" || event.type === "stop_playback") {
    const existingIdx = messages.findIndex(
      (m) =>
        m.role === "assistant" &&
        m.turnId === event.turn_id &&
        m.status === "streaming"
    );
    if (existingIdx >= 0) {
      const updated = [...messages];
      updated[existingIdx] = {
        ...updated[existingIdx],
        status: "cancelled",
      };
      return updated;
    }
  }

  if (event.type === "short_utterance_rejected") {
    return messages.filter(
      (m) => !(m.role === "user" && m.status === "partial")
    );
  }

  return messages;
}

/**
 * Derives visual context freshness from real camera state and backend inference events.
 * Never invents freshness via client-side timers.
 */
export function deriveVisualFreshnessFromEvent(
  cameraStatus: CameraStatus,
  event: AudioServerEvent
): VisualContextFreshness | null {
  if (cameraStatus !== "active") {
    return "unavailable";
  }
  if (event.type === "inference_started") {
    const evWithOptional = event as AudioServerEvent & {
      visual_context_fresh?: boolean;
      visual_context_age_ms?: number;
    };
    if (typeof evWithOptional.visual_context_fresh === "boolean") {
      return evWithOptional.visual_context_fresh ? "fresh" : "expired";
    }
    if (event.selected_frames > 0) {
      return "fresh";
    }
    return "unavailable";
  }
  return null;
}
