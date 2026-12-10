import { useRef, useState } from "react";
import { AudioCaptureController, startAudioCapture } from "./audio/audioCapture";
import { AudioServerEvent, AudioSocketClient } from "./audio/audioSocket";
import { PlaybackStateController } from "./playback/playbackState";
import { startVideoCapture, VideoCaptureController } from "./video/videoCapture";
import { VideoSocketClient } from "./video/videoSocket";

export default function App() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [events, setEvents] = useState<string[]>([]);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const audioCapRef = useRef<AudioCaptureController | null>(null);
  const videoCapRef = useRef<VideoCaptureController | null>(null);
  const audioWsRef = useRef<AudioSocketClient | null>(null);
  const videoWsRef = useRef<VideoSocketClient | null>(null);
  const playbackRef = useRef(new PlaybackStateController());

  const logEvent = (msg: string) => {
    setEvents((prev) => [`[${new Date().toISOString()}] ${msg}`, ...prev].slice(0, 50));
  };

  const handleStart = async () => {
    const res = await fetch("/api/session", { method: "POST" });
    const data = (await res.json()) as { session_id: string };
    const sid = data.session_id;
    setSessionId(sid);

    const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsBase = `${wsProtocol}//${window.location.host}`;

    const audioWs = new AudioSocketClient(sid, wsBase, playbackRef.current, {
      onServerEvent: (ev: AudioServerEvent) => logEvent(JSON.stringify(ev)),
    });
    const videoWs = new VideoSocketClient(sid, wsBase);

    await Promise.all([audioWs.connect(), videoWs.connect()]);
    audioWsRef.current = audioWs;
    videoWsRef.current = videoWs;

    audioCapRef.current = await startAudioCapture((chunk) => {
      audioWs.sendAudioChunk(chunk);
    });
    videoCapRef.current = await startVideoCapture(
      (frame) => {
        videoWs.sendFrame(frame);
      },
      { previewElement: videoRef.current ?? undefined }
    );

    setRunning(true);
    logEvent(`Session started: ${sid}`);
  };

  const handleStop = async () => {
    await audioCapRef.current?.stop();
    videoCapRef.current?.stop();
    audioWsRef.current?.close();
    videoWsRef.current?.close();
    if (sessionId) {
      await fetch(`/api/session/${sessionId}`, { method: "DELETE" });
    }
    setRunning(false);
    logEvent("Session stopped");
  };

  return (
    <main style={{ fontFamily: "system-ui, sans-serif", padding: "1.5rem", maxWidth: 800 }}>
      <h1>Real-Time Multimodal Voice Agent (Phase 1)</h1>
      <div style={{ display: "flex", gap: "0.75rem", marginBottom: "1rem" }}>
        <button onClick={handleStart} disabled={running}>
          Start Session
        </button>
        <button onClick={handleStop} disabled={!running}>
          Stop Session
        </button>
      </div>
      <p>Session: {sessionId ?? "none"}</p>
      <video ref={videoRef} muted playsInline style={{ width: 320, background: "#111" }} />
      <h2>Events</h2>
      <pre style={{ background: "#f5f5f5", padding: "0.75rem", maxHeight: 300, overflow: "auto" }}>
        {events.join("\n")}
      </pre>
    </main>
  );
}
