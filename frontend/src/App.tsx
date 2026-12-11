import { useRef, useState } from "react";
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

export default function App() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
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
        onServerEvent: (ev: AudioServerEvent) => {
          if (ev.type === "inference_started") {
            playerRef.current.recordLastVoicedSample(ev.last_voiced_timestamp_us / 1000);
            playerRef.current.startTurn(ev.turn_id, ev.turn_seq, ev.request_id);
          } else if (ev.type === "inference_cancelled" || ev.type === "stop_playback") {
            playerRef.current.cancelTurn(ev.turn_id);
          } else if (ev.type === "tts_completed") {
            const lat = playerRef.current.currentLatencyMetrics;
            if (lat) {
              logEvent(`browser_latency=${JSON.stringify(lat)}`);
            }
          }
          logEvent(JSON.stringify(ev));
        },
        onBinaryAudio: (buf: ArrayBuffer) => {
          playerRef.current.handleBinaryFrame(buf);
        },
      });
      videoWs = new VideoSocketClient(sid, wsBase);

      await Promise.all([audioWs.connect(), videoWs.connect()]);
      partial.closeAudioSocket = () => audioWs?.close();
      partial.closeVideoSocket = () => videoWs?.close();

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
      logEvent(`Session started: ${sid}`);
    } catch (err) {
      const reason = classifyStartupError(err);
      setErrorMsg(reason);
      logEvent(`Startup failed, rolling back: ${reason}`);
      const cleanupErrors = await safeCleanupResources(partial);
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
    logEvent("Session stopped");
  };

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
      </div>
      {errorMsg && (
        <p role="alert" style={{ color: "#b91c1c", fontWeight: 600 }}>
          Error: {errorMsg}
        </p>
      )}
      <p>Session: {sessionId ?? "none"}</p>
      <video ref={videoRef} muted playsInline style={{ width: 320, background: "#111" }} />
      <h2>Events</h2>
      <pre style={{ background: "#f5f5f5", padding: "0.75rem", maxHeight: 300, overflow: "auto" }}>
        {events.join("\n")}
      </pre>
    </main>
  );
}
