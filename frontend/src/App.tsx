import { useEffect, useRef, useState } from "react";
import { AudioCaptureController, startAudioCapture } from "./audio/audioCapture";
import { AudioServerEvent, AudioSocketClient } from "./audio/audioSocket";
import { PlaybackStateController } from "./playback/playbackState";
import { StreamingAudioPlayer } from "./playback/streamingAudioPlayer";
import {
  ActiveSessionResources,
  classifyStartupError,
  safeCleanupResources,
} from "./sessionLifecycle";
import { startVideoCapture, VideoCaptureController } from "./video/videoCapture";
import { VideoSocketClient } from "./video/videoSocket";

type AgentUiStatus =
  | "idle"
  | "listening"
  | "transcribing"
  | "thinking"
  | "speaking"
  | "interrupted"
  | "rate_limited"
  | "connection_lost"
  | "session_failed";

export function formatRecoverableError(ev: {
  error_code?: string;
  recoverable?: boolean;
  retry_after_s?: number;
  error?: string;
}): string {
  if (ev.error_code === "rate_limit") {
    const wait =
      typeof ev.retry_after_s === "number" && ev.retry_after_s > 0
        ? ` Please wait ~${Math.ceil(ev.retry_after_s)}s and speak again.`
        : " Please wait a moment and speak again.";
    return `Provider rate limit reached.${wait}`;
  }
  if (ev.error_code === "timeout") {
    return "The response timed out. Please try speaking again.";
  }
  return "An inference error occurred. You can continue speaking or restart the session.";
}

export default function App() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [agentStatus, setAgentStatus] = useState<AgentUiStatus>("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [recoverableNotice, setRecoverableNotice] = useState<string | null>(null);
  const [events, setEvents] = useState<string[]>([]);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const activeRef = useRef<ActiveSessionResources | null>(null);
  const playbackRef = useRef(new PlaybackStateController());
  const playerRef = useRef(new StreamingAudioPlayer(playbackRef.current));

  const logEvent = (msg: string) => {
    setEvents((prev) => [`[${new Date().toISOString()}] ${msg}`, ...prev].slice(0, 50));
  };

  const handleStart = async () => {
    setErrorMsg(null);
    setRecoverableNotice(null);
    setStarting(true);

    const partial: Partial<ActiveSessionResources> = {};
    let audioCap: AudioCaptureController | null = null;
    let videoCap: VideoCaptureController | null = null;
    let audioWs: AudioSocketClient | null = null;
    let videoWs: VideoSocketClient | null = null;

    try {
      const res = await fetch("/api/session", { method: "POST" });
      if (!res.ok) {
        throw new Error(`Failed to create session (HTTP ${res.status})`);
      }
      const data = (await res.json()) as { session_id: string };
      const sid = data.session_id;
      partial.sessionId = sid;
      partial.deleteSession = async () => {
        await fetch(`/api/session/${sid}`, { method: "DELETE" });
      };

      const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsBase = `${wsProtocol}//${window.location.host}`;

      await playerRef.current.ensureAudioContext();

      audioWs = new AudioSocketClient(sid, wsBase, playbackRef.current, {
        onClose: () => {
          if (activeRef.current) {
            setAgentStatus("connection_lost");
            setErrorMsg("Connection lost. Click Reconnect Session to start a new session.");
          }
        },
        onError: () => {
          if (activeRef.current) {
            setAgentStatus("connection_lost");
          }
        },
        onServerEvent: (ev: AudioServerEvent) => {
          if (ev.type === "speech_start") {
            setRecoverableNotice(null);
            setAgentStatus("listening");
          } else if (ev.type === "asr_partial") {
            setAgentStatus("transcribing");
          } else if (ev.type === "asr_final") {
            setAgentStatus("thinking");
          } else if (ev.type === "inference_started") {
            setAgentStatus("thinking");
            playerRef.current.recordLastVoicedSample(ev.last_voiced_timestamp_us / 1000);
            playerRef.current.startTurn(ev.turn_id, ev.turn_seq, ev.request_id);
          } else if (ev.type === "tts_started") {
            setAgentStatus("speaking");
          } else if (ev.type === "inference_cancelled" || ev.type === "stop_playback") {
            setAgentStatus("interrupted");
            playerRef.current.cancelTurn(ev.turn_id);
          } else if (ev.type === "tts_completed") {
            setAgentStatus("listening");
            const lat = playerRef.current.currentLatencyMetrics;
            if (lat) {
              logEvent(`browser_latency=${JSON.stringify(lat)}`);
            }
          } else if (ev.type === "inference_error") {
            const safeMsg = formatRecoverableError(ev);
            if (ev.error_code === "rate_limit" || ev.recoverable) {
              setAgentStatus(ev.error_code === "rate_limit" ? "rate_limited" : "listening");
              setRecoverableNotice(safeMsg);
            } else {
              setAgentStatus("session_failed");
              setErrorMsg(safeMsg);
            }
          } else if (ev.type === "session_error") {
            setAgentStatus("session_failed");
            setErrorMsg("Session error occurred. Please restart the session.");
          }
          logEvent(JSON.stringify(ev));
        },
        onBinaryAudio: (buf: ArrayBuffer) => {
          try {
            playerRef.current.handleBinaryFrame(buf);
          } catch (err) {
            logEvent(`Binary audio error: ${String(err)}`);
          }
        },
      });
      videoWs = new VideoSocketClient(sid, wsBase);
      partial.closeAudioSocket = () => audioWs?.close();
      partial.closeVideoSocket = () => videoWs?.close();

      await Promise.all([audioWs.connect(), videoWs.connect()]);

      audioCap = await startAudioCapture((chunk) => {
        audioWs?.sendAudioChunk(chunk);
      });
      partial.stopAudioCapture = () => audioCap!.stop();

      videoCap = await startVideoCapture(
        (frame) => {
          videoWs?.sendFrame(frame);
        },
        { previewElement: videoRef.current ?? undefined }
      );
      partial.stopVideoCapture = () => videoCap!.stop();

      activeRef.current = partial as ActiveSessionResources;
      setSessionId(sid);
      setRunning(true);
      setAgentStatus("listening");
      logEvent(`Session started: ${sid}`);
    } catch (err) {
      const reason = classifyStartupError(err);
      setErrorMsg(reason);
      logEvent(`Startup failed, rolling back: ${reason}`);
      const cleanupErrors = await safeCleanupResources(partial);
      await playerRef.current.close().catch(() => {});
      if (cleanupErrors.length > 0) {
        logEvent(`Rollback warnings: ${cleanupErrors.join("; ")}`);
      }
      activeRef.current = null;
      setSessionId(null);
      setRunning(false);
    } finally {
      setStarting(false);
    }
  };

  const handleStop = async () => {
    const resources = activeRef.current;
    activeRef.current = null;
    if (resources) {
      const cleanupErrors = await safeCleanupResources(resources);
      if (cleanupErrors.length > 0) {
        logEvent(`Shutdown warnings: ${cleanupErrors.join("; ")}`);
      }
    }
    await playerRef.current.close();
    playbackRef.current.reset();
    setSessionId(null);
    setRunning(false);
    setAgentStatus("idle");
    setRecoverableNotice(null);
    logEvent("Session stopped");
  };

  const handleReconnect = async () => {
    await handleStop();
    await handleStart();
  };

  useEffect(() => {
    return () => {
      const resources = activeRef.current;
      activeRef.current = null;
      if (resources) {
        void safeCleanupResources(resources);
      }
      void playerRef.current.close().catch(() => {});
    };
  }, []);

  return (
    <main style={{ fontFamily: "system-ui, sans-serif", padding: "1.5rem", maxWidth: 800 }}>
      <h1>Real-Time Multimodal Voice Agent (Phase 1)</h1>
      <div style={{ display: "flex", gap: "0.75rem", marginBottom: "1rem" }}>
        <button onClick={handleStart} disabled={running || starting}>
          {starting ? "Starting..." : "Start Session"}
        </button>
        <button onClick={handleStop} disabled={!running}>
          Stop Session
        </button>
        {(agentStatus === "connection_lost" || agentStatus === "session_failed") && (
          <button onClick={handleReconnect} disabled={starting}>
            Reconnect Session
          </button>
        )}
      </div>
      {recoverableNotice && (
        <div role="status" style={{ color: "#92400e", background: "#fef3c7", padding: "0.5rem 0.75rem", marginBottom: "0.75rem" }}>
          <span>{recoverableNotice}</span>{" "}
          <button onClick={() => setRecoverableNotice(null)} style={{ marginLeft: "0.5rem" }}>
            Dismiss
          </button>
        </div>
      )}
      {errorMsg && (
        <p role="alert" style={{ color: "#b91c1c", fontWeight: 600 }}>
          Error: {errorMsg}
        </p>
      )}
      <p>
        Session: {sessionId ?? "none"} | Status: <strong>{agentStatus}</strong>
      </p>
      <video ref={videoRef} muted playsInline style={{ width: 320, background: "#111" }} />
      <h2>Events</h2>
      <pre style={{ background: "#f5f5f5", padding: "0.75rem", maxHeight: 300, overflow: "auto" }}>
        {events.join("\n")}
      </pre>
    </main>
  );
}
