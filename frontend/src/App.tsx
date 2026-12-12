import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AudioCaptureController, startAudioCapture } from "./audio/audioCapture";
import { AudioServerEvent, AudioSocketClient } from "./audio/audioSocket";
import { CameraPreview } from "./components/camera/CameraPreview";
import { ConversationPanel } from "./components/conversation/ConversationPanel";
import { AppHeader } from "./components/layout/AppHeader";
import { SessionMetrics } from "./components/metrics/SessionMetrics";
import { MediaDeviceOption, SettingsPanel } from "./components/settings/SettingsPanel";
import { AudioWaveform } from "./components/voice/AudioWaveform";
import { MicrophoneControl } from "./components/voice/MicrophoneControl";
import { VoiceOrb } from "./components/voice/VoiceOrb";
import { PlaybackStateController } from "./playback/playbackState";
import { StreamingAudioPlayer } from "./playback/streamingAudioPlayer";
import {
  ActiveSessionResources,
  classifyStartupError,
  safeCleanupResources,
} from "./sessionLifecycle";
import {
  AgentUiStatus,
  CameraStatus,
  ConnectionStatus,
  ConversationMessage,
  STATUS_DISPLAY_MAP,
  SessionMetricsSnapshot,
  VisualContextFreshness,
  createEmptyMetricsSnapshot,
  deriveVisualFreshnessFromEvent,
  reduceConversationMessages,
} from "./state/voiceUiState";
import { startVideoCapture, VideoCaptureController } from "./video/videoCapture";
import { VideoSocketClient } from "./video/videoSocket";

export type { AgentUiStatus };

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

function classifyCameraError(err: unknown): CameraStatus {
  if (err instanceof DOMException) {
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      return "denied";
    }
    if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
      return "unavailable";
    }
  }
  return "unavailable";
}

export default function App() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [agentStatus, setAgentStatus] = useState<AgentUiStatus>("idle");
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>("disconnected");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [recoverableNotice, setRecoverableNotice] = useState<string | null>(null);
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [metrics, setMetrics] = useState<SessionMetricsSnapshot>(
    createEmptyMetricsSnapshot
  );

  const [cameraEnabled, setCameraEnabled] = useState(true);
  const [cameraStatus, setCameraStatus] = useState<CameraStatus>("off");
  const [visualFreshness, setVisualFreshness] =
    useState<VisualContextFreshness>("unavailable");

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(() =>
    typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-reduced-motion: reduce)").matches
      : false
  );
  const [audioDevices, setAudioDevices] = useState<MediaDeviceOption[]>([]);
  const [videoDevices, setVideoDevices] = useState<MediaDeviceOption[]>([]);
  const [selectedAudioDeviceId, setSelectedAudioDeviceId] = useState("");
  const [selectedVideoDeviceId, setSelectedVideoDeviceId] = useState("");

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const activeRef = useRef<ActiveSessionResources | null>(null);
  const audioCapRef = useRef<AudioCaptureController | null>(null);
  const audioWsRef = useRef<AudioSocketClient | null>(null);
  const videoCapRef = useRef<VideoCaptureController | null>(null);
  const videoWsRef = useRef<VideoSocketClient | null>(null);
  const nextAudioSeqRef = useRef(0);
  const nextVideoSeqRef = useRef(0);
  const cameraStatusRef = useRef<CameraStatus>("off");
  const startingRef = useRef(false);
  const sessionGenerationRef = useRef(0);
  const mountedRef = useRef(true);
  const playbackRef = useRef(new PlaybackStateController());
  const playerRef = useRef(new StreamingAudioPlayer(playbackRef.current));

  const refreshDeviceList = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) {
      return;
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      setAudioDevices(
        devices
          .filter((d) => d.kind === "audioinput")
          .map((d) => ({ deviceId: d.deviceId, label: d.label }))
      );
      setVideoDevices(
        devices
          .filter((d) => d.kind === "videoinput")
          .map((d) => ({ deviceId: d.deviceId, label: d.label }))
      );
    } catch {
      // Device enumeration may be restricted before permissions are granted.
    }
  }, []);

  const updateCameraStatus = useCallback((next: CameraStatus) => {
    cameraStatusRef.current = next;
    setCameraStatus(next);
    if (next !== "active") {
      setVisualFreshness("unavailable");
    }
  }, []);

  const startCameraIntoSession = useCallback(
    async (videoWs: VideoSocketClient, deviceId: string) => {
      const myGen = sessionGenerationRef.current;
      updateCameraStatus("requesting");
      try {
        let createdCap: VideoCaptureController | null = null;
        const videoCap = await startVideoCapture(
          (frame) => {
            nextVideoSeqRef.current = frame.sequence + 1;
            videoWs.sendFrame(frame);
          },
          {
            previewElement: videoRef.current ?? undefined,
            deviceId: deviceId || undefined,
            initialSequence: nextVideoSeqRef.current,
            onEnded: () => {
              if (
                sessionGenerationRef.current === myGen &&
                activeRef.current &&
                videoCapRef.current === createdCap
              ) {
                videoCapRef.current = null;
                activeRef.current.stopVideoCapture = () => {};
                createdCap?.stop();
                audioWsRef.current?.notifyCameraState(false);
                updateCameraStatus("unavailable");
                setRecoverableNotice(
                  "Camera disconnected. Select another camera in Settings or toggle camera off/on."
                );
              }
            },
          }
        );
        createdCap = videoCap;
        if (sessionGenerationRef.current !== myGen || !activeRef.current) {
          videoCap.stop();
          return null;
        }
        videoCapRef.current = videoCap;
        activeRef.current.stopVideoCapture = () => videoCap.stop();
        updateCameraStatus("active");
        setVisualFreshness("refreshing");
        return videoCap;
      } catch (err) {
        if (sessionGenerationRef.current === myGen) {
          videoCapRef.current = null;
          updateCameraStatus(classifyCameraError(err));
        }
        return null;
      }
    },
    [updateCameraStatus]
  );

  const handleSelectAudioDevice = useCallback(
    async (deviceId: string) => {
      setSelectedAudioDeviceId(deviceId);
      const activeAudioWs = audioWsRef.current;
      if (!activeRef.current || !activeAudioWs) {
        return;
      }
      const myGen = sessionGenerationRef.current;
      const oldCap = audioCapRef.current;
      audioCapRef.current = null;
      activeRef.current.stopAudioCapture = async () => {};
      if (oldCap) {
        await oldCap.stop().catch(() => {});
      }
      if (sessionGenerationRef.current !== myGen || !activeRef.current) {
        return;
      }
      try {
        let createdCap: AudioCaptureController | null = null;
        const nextCap = await startAudioCapture(
          (chunk) => {
            nextAudioSeqRef.current = chunk.sequence + 1;
            activeAudioWs.sendAudioChunk(chunk);
          },
          "/pcmChunkProcessor.js",
          {
            deviceId: deviceId || undefined,
            initialSequence: nextAudioSeqRef.current,
            onEnded: () => {
              if (
                sessionGenerationRef.current === myGen &&
                activeRef.current &&
                audioCapRef.current === createdCap
              ) {
                audioCapRef.current = null;
                activeRef.current.stopAudioCapture = async () => {};
                void createdCap?.stop().catch(() => {});
                setRecoverableNotice(
                  "Microphone disconnected. Select another microphone in Settings or reconnect."
                );
              }
            },
          }
        );
        createdCap = nextCap;
        if (sessionGenerationRef.current !== myGen || !activeRef.current) {
          await nextCap.stop().catch(() => {});
          return;
        }
        audioCapRef.current = nextCap;
        activeRef.current.stopAudioCapture = () => nextCap.stop();
        setRecoverableNotice(null);
        void refreshDeviceList();
      } catch (err) {
        if (sessionGenerationRef.current === myGen) {
          setRecoverableNotice(
            `Unable to switch microphone (${classifyStartupError(err)}).`
          );
        }
      }
    },
    [refreshDeviceList]
  );

  const handleSelectVideoDevice = useCallback(
    async (deviceId: string) => {
      setSelectedVideoDeviceId(deviceId);
      const activeVideoWs = videoWsRef.current;
      if (!activeRef.current || !activeVideoWs || !cameraEnabled) {
        return;
      }
      const oldCap = videoCapRef.current;
      videoCapRef.current = null;
      activeRef.current.stopVideoCapture = () => {};
      oldCap?.stop();
      setRecoverableNotice(null);
      await startCameraIntoSession(activeVideoWs, deviceId);
      void refreshDeviceList();
    },
    [cameraEnabled, refreshDeviceList, startCameraIntoSession]
  );

  const handleToggleCamera = useCallback(async () => {
    const nextEnabled = !cameraEnabled;
    setCameraEnabled(nextEnabled);

    if (!activeRef.current || !videoWsRef.current) {
      if (!nextEnabled) {
        updateCameraStatus("off");
      }
      return;
    }

    if (!nextEnabled) {
      if (videoCapRef.current) {
        videoCapRef.current.stop();
        videoCapRef.current = null;
      }
      if (activeRef.current) {
        activeRef.current.stopVideoCapture = () => {};
      }
      updateCameraStatus("off");
      audioWsRef.current?.notifyCameraState(false);
    } else {
      audioWsRef.current?.notifyCameraState(true);
      await startCameraIntoSession(videoWsRef.current, selectedVideoDeviceId);
    }
  }, [cameraEnabled, selectedVideoDeviceId, startCameraIntoSession, updateCameraStatus]);

  const handleStart = async () => {
    if (startingRef.current || activeRef.current) {
      return;
    }
    startingRef.current = true;
    const myGen = ++sessionGenerationRef.current;
    setErrorMsg(null);
    setRecoverableNotice(null);
    setMessages([]);
    setStarting(true);
    setConnectionStatus((prev) =>
      prev === "disconnected" ? "connecting" : "reconnecting"
    );

    const partial: Partial<ActiveSessionResources> = {};
    let audioCap: AudioCaptureController | null = null;
    let videoCap: VideoCaptureController | null = null;
    let audioWs: AudioSocketClient | null = null;
    let videoWs: VideoSocketClient | null = null;

    try {
      const viteEnv = (
        import.meta as ImportMeta & { env?: Record<string, string | undefined> }
      ).env;
      const apiAuthToken = (viteEnv?.VITE_API_AUTH_TOKEN ?? "").trim();
      const authHeaders: HeadersInit | undefined = apiAuthToken
        ? { Authorization: `Bearer ${apiAuthToken}` }
        : undefined;
      const res = await fetch("/api/session", {
        method: "POST",
        headers: authHeaders,
      });
      if (!res.ok) {
        throw new Error(`Failed to create session (HTTP ${res.status})`);
      }
      const data = (await res.json()) as {
        session_id: string;
        pipeline_mode?: string;
      };
      const sid = data.session_id;
      partial.sessionId = sid;
      partial.deleteSession = async () => {
        await fetch(`/api/session/${sid}`, {
          method: "DELETE",
          headers: authHeaders,
        });
      };

      setMetrics({
        ...createEmptyMetricsSnapshot(),
        pipelineMode: data.pipeline_mode ?? null,
      });

      const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsBase = `${wsProtocol}//${window.location.host}`;

      await playerRef.current.ensureAudioContext();
      nextAudioSeqRef.current = 0;
      nextVideoSeqRef.current = 0;

      audioWs = new AudioSocketClient(sid, wsBase, playbackRef.current, {
        onClose: () => {
          if (activeRef.current) {
            setConnectionStatus("error");
            setAgentStatus("connection_lost");
            setErrorMsg(
              "Connection lost. Click Reconnect Session to start a new session."
            );
          }
        },
        onError: () => {
          if (activeRef.current) {
            setConnectionStatus("error");
            setAgentStatus("connection_lost");
          }
        },
        onServerEvent: (ev: AudioServerEvent) => {
          setMessages((prev) => reduceConversationMessages(prev, ev));

          const nextFreshness = deriveVisualFreshnessFromEvent(
            cameraStatusRef.current,
            ev
          );
          if (nextFreshness !== null) {
            setVisualFreshness(nextFreshness);
          }

          if (ev.type === "speech_start") {
            setRecoverableNotice(null);
            setAgentStatus("listening");
          } else if (ev.type === "short_utterance_rejected") {
            setAgentStatus("listening");
          } else if (ev.type === "asr_partial") {
            setAgentStatus("transcribing");
          } else if (ev.type === "asr_final") {
            setAgentStatus("thinking");
            const evOpt = ev as AudioServerEvent & {
              asr_finalization_ms?: number;
              post_utterance_finalization_ms?: number;
            };
            const asrMs =
              typeof evOpt.post_utterance_finalization_ms === "number"
                ? evOpt.post_utterance_finalization_ms
                : evOpt.asr_finalization_ms;
            if (typeof asrMs === "number") {
              setMetrics((prev) => ({
                ...prev,
                asrFinalizationMs: asrMs,
              }));
            }
          } else if (ev.type === "inference_started") {
            setAgentStatus("thinking");
            const evOpt = ev as AudioServerEvent & { pipeline_mode?: string };
            if (typeof evOpt.pipeline_mode === "string") {
              setMetrics((prev) => ({
                ...prev,
                pipelineMode: evOpt.pipeline_mode ?? prev.pipelineMode,
              }));
            }
            playerRef.current.recordLastVoicedSample(ev.last_voiced_timestamp_us / 1000);
            playerRef.current.startTurn(ev.turn_id, ev.turn_seq, ev.request_id);
          } else if (ev.type === "tts_started") {
            setAgentStatus("speaking");
          } else if (ev.type === "inference_cancelled" || ev.type === "stop_playback") {
            setAgentStatus("interrupted");
            playerRef.current.cancelTurn(ev.turn_id);
          } else if (ev.type === "tts_completed") {
            setAgentStatus("listening");
            const evOpt = ev as AudioServerEvent & {
              stage_timings_ms?: { llm_ttft_ms?: number };
            };
            const lat = playerRef.current.currentLatencyMetrics;
            setMetrics((prev) => ({
              ...prev,
              ttfabMs: lat?.ttfabRecvMs ?? prev.ttfabMs,
              ttfasMs:
                lat &&
                lat.firstAudioScheduledMs !== null &&
                lat.lastVoicedSampleMs !== null
                  ? Math.max(0, lat.firstAudioScheduledMs - lat.lastVoicedSampleMs)
                  : prev.ttfasMs,
              estAudibleMs: lat?.ttfapEstMs ?? prev.estAudibleMs,
              llmTtftMs:
                typeof evOpt.stage_timings_ms?.llm_ttft_ms === "number"
                  ? evOpt.stage_timings_ms.llm_ttft_ms
                  : prev.llmTtftMs,
            }));
          } else if (ev.type === "inference_error") {
            const safeMsg = formatRecoverableError(ev);
            if (ev.error_code === "rate_limit" || ev.recoverable) {
              setAgentStatus(
                ev.error_code === "rate_limit" ? "rate_limited" : "listening"
              );
              setRecoverableNotice(safeMsg);
            } else {
              setAgentStatus("session_failed");
              setErrorMsg(safeMsg);
            }
          } else if (ev.type === "session_error") {
            setAgentStatus("session_failed");
            setErrorMsg("Session error occurred. Please restart the session.");
          }
        },
        onBinaryAudio: (buf: ArrayBuffer) => {
          try {
            playerRef.current.handleBinaryFrame(buf);
            const lat = playerRef.current.currentLatencyMetrics;
            if (lat) {
              setMetrics((prev) => ({
                ...prev,
                ttfabMs: lat.ttfabRecvMs ?? prev.ttfabMs,
                ttfasMs:
                  lat.firstAudioScheduledMs !== null && lat.lastVoicedSampleMs !== null
                    ? Math.max(0, lat.firstAudioScheduledMs - lat.lastVoicedSampleMs)
                    : prev.ttfasMs,
                estAudibleMs: lat.ttfapEstMs ?? prev.estAudibleMs,
              }));
            }
          } catch {
            // Malformed binary frames are safely ignored after player validation.
          }
        },
      }, apiAuthToken || undefined);
      videoWs = new VideoSocketClient(sid, wsBase, {
        onClose: () => {
          if (activeRef.current && videoWsRef.current === videoWs) {
            updateCameraStatus("unavailable");
          }
        },
        onError: () => {
          if (activeRef.current && videoWsRef.current === videoWs) {
            updateCameraStatus("unavailable");
          }
        },
      }, apiAuthToken || undefined);
      videoWsRef.current = videoWs;
      audioWsRef.current = audioWs;
      partial.closeAudioSocket = () => audioWs?.close();
      partial.closeVideoSocket = () => videoWs?.close();

      await Promise.all([audioWs.connect(), videoWs.connect()]);
      if (sessionGenerationRef.current !== myGen || !mountedRef.current) {
        await safeCleanupResources(partial);
        return;
      }
      audioWs.notifyCameraState(cameraEnabled);

      let createdAudioCap: AudioCaptureController | null = null;
      audioCap = await startAudioCapture(
        (chunk) => {
          nextAudioSeqRef.current = chunk.sequence + 1;
          audioWs?.sendAudioChunk(chunk);
        },
        "/pcmChunkProcessor.js",
        {
          deviceId: selectedAudioDeviceId || undefined,
          initialSequence: nextAudioSeqRef.current,
          onEnded: () => {
            if (
              sessionGenerationRef.current === myGen &&
              activeRef.current &&
              audioCapRef.current === createdAudioCap
            ) {
              audioCapRef.current = null;
              activeRef.current.stopAudioCapture = async () => {};
              void createdAudioCap?.stop().catch(() => {});
              setRecoverableNotice(
                "Microphone disconnected. Select another microphone in Settings or reconnect."
              );
            }
          },
        }
      );
      createdAudioCap = audioCap;
      audioCapRef.current = audioCap;
      partial.stopAudioCapture = () => audioCap!.stop();
      if (sessionGenerationRef.current !== myGen || !mountedRef.current) {
        await safeCleanupResources(partial);
        return;
      }

      if (cameraEnabled) {
        updateCameraStatus("requesting");
        try {
          let createdVideoCap: VideoCaptureController | null = null;
          videoCap = await startVideoCapture(
            (frame) => {
              nextVideoSeqRef.current = frame.sequence + 1;
              videoWs?.sendFrame(frame);
            },
            {
              previewElement: videoRef.current ?? undefined,
              deviceId: selectedVideoDeviceId || undefined,
              initialSequence: nextVideoSeqRef.current,
              onEnded: () => {
                if (
                  sessionGenerationRef.current === myGen &&
                  activeRef.current &&
                  videoCapRef.current === createdVideoCap
                ) {
                  videoCapRef.current = null;
                  activeRef.current.stopVideoCapture = () => {};
                  createdVideoCap?.stop();
                  audioWsRef.current?.notifyCameraState(false);
                  updateCameraStatus("unavailable");
                  setRecoverableNotice(
                    "Camera disconnected. Select another camera in Settings or toggle camera off/on."
                  );
                }
              },
            }
          );
          createdVideoCap = videoCap;
          if (sessionGenerationRef.current !== myGen || !mountedRef.current) {
            videoCap.stop();
            await safeCleanupResources(partial);
            return;
          }
          videoCapRef.current = videoCap;
          partial.stopVideoCapture = () => videoCap!.stop();
          updateCameraStatus("active");
          setVisualFreshness("refreshing");
        } catch (camErr) {
          // Camera is optional; keep audio session running if camera fails or is denied.
          videoCapRef.current = null;
          updateCameraStatus(classifyCameraError(camErr));
        }
      } else {
        updateCameraStatus("off");
      }

      activeRef.current = partial as ActiveSessionResources;
      setSessionId(sid);
      setRunning(true);
      setConnectionStatus("connected");
      setAgentStatus("listening");
      void refreshDeviceList();
    } catch (err) {
      const reason = classifyStartupError(err);
      setErrorMsg(reason);
      setConnectionStatus("error");
      await safeCleanupResources(partial);
      await playerRef.current.close().catch(() => {});
      activeRef.current = null;
      audioCapRef.current = null;
      audioWsRef.current = null;
      videoCapRef.current = null;
      videoWsRef.current = null;
      nextAudioSeqRef.current = 0;
      nextVideoSeqRef.current = 0;
      updateCameraStatus("off");
      setSessionId(null);
      setRunning(false);
    } finally {
      startingRef.current = false;
      setStarting(false);
    }
  };

  const handleStop = async () => {
    sessionGenerationRef.current += 1;
    const resources = activeRef.current;
    activeRef.current = null;
    audioCapRef.current = null;
    audioWsRef.current = null;
    videoCapRef.current = null;
    videoWsRef.current = null;
    nextAudioSeqRef.current = 0;
    nextVideoSeqRef.current = 0;
    if (resources) {
      await safeCleanupResources(resources);
    }
    await playerRef.current.close();
    playbackRef.current.reset();
    updateCameraStatus("off");
    setSessionId(null);
    setRunning(false);
    setConnectionStatus("disconnected");
    setAgentStatus("idle");
    setRecoverableNotice(null);
  };

  const handleReconnect = async () => {
    setConnectionStatus("reconnecting");
    await handleStop();
    await handleStart();
  };

  useEffect(() => {
    mountedRef.current = true;
    playerRef.current.setLifecycleCallbacks({
      onPlaybackStarted: (turnId) => {
        audioWsRef.current?.notifyPlaybackStarted(turnId);
      },
      onPlaybackEnded: (turnId) => {
        audioWsRef.current?.notifyPlaybackEnded(turnId);
        if (mountedRef.current) {
          setAgentStatus((prev) => (prev === "speaking" ? "listening" : prev));
        }
      },
    });
    return () => {
      mountedRef.current = false;
      sessionGenerationRef.current += 1;
      playerRef.current.setLifecycleCallbacks({});
      const resources = activeRef.current;
      activeRef.current = null;
      audioCapRef.current = null;
      audioWsRef.current = null;
      videoCapRef.current = null;
      videoWsRef.current = null;
      if (resources) {
        void safeCleanupResources(resources);
      }
      void playerRef.current.close().catch(() => {});
    };
  }, []);

  const statusInfo = STATUS_DISPLAY_MAP[agentStatus];

  const livePreviewMessage = useMemo(() => {
    const activePartial = [...messages]
      .reverse()
      .find((m) => m.role === "user" && m.status === "partial");
    if (activePartial) {
      return { tag: "Live Transcript", text: activePartial.text };
    }
    const activeAssistant = [...messages]
      .reverse()
      .find((m) => m.role === "assistant" && m.status === "streaming");
    if (activeAssistant) {
      return { tag: "Assistant Response", text: activeAssistant.text };
    }
    return null;
  }, [messages]);

  return (
    <div
      className="app-shell"
      data-reduced-motion={reducedMotion ? "true" : "false"}
    >
      <AppHeader
        connectionStatus={connectionStatus}
        running={running}
        starting={starting}
        onOpenSettings={() => {
          void refreshDeviceList();
          setSettingsOpen(true);
        }}
        onStopSession={handleStop}
      />

      {recoverableNotice && (
        <div className="banner banner-warning" role="status" aria-live="polite">
          <span>{recoverableNotice}</span>
          <button
            type="button"
            className="btn"
            style={{ padding: "4px 10px", fontSize: "0.78rem" }}
            onClick={() => setRecoverableNotice(null)}
          >
            Dismiss
          </button>
        </div>
      )}

      {errorMsg && (
        <div className="banner banner-error" role="alert">
          <span>{errorMsg}</span>
          {running && (
            <button
              type="button"
              className="btn"
              style={{ padding: "4px 10px", fontSize: "0.78rem" }}
              onClick={handleReconnect}
              disabled={starting}
            >
              Reconnect
            </button>
          )}
        </div>
      )}

      <main className="workspace-grid">
        <section className="card voice-stage" aria-label="Voice assistant workspace">
          <div className="voice-center">
            <VoiceOrb status={agentStatus} />
            <AudioWaveform status={agentStatus} active={statusInfo.waveformActive} />

            <div className="status-block" aria-live="polite">
              <h2 className="status-label">{statusInfo.label}</h2>
              <p className="status-hint">{statusInfo.hint}</p>
            </div>

            <div className="live-transcript-box">
              {livePreviewMessage ? (
                <>
                  <span className="live-transcript-tag">
                    {livePreviewMessage.tag}
                  </span>
                  <p className="live-transcript-text">{livePreviewMessage.text}</p>
                </>
              ) : (
                <p className="live-transcript-placeholder">
                  {running
                    ? "Listening for speech…"
                    : "Start a session to see live speech recognition here."}
                </p>
              )}
            </div>
          </div>

          <MicrophoneControl
            running={running}
            starting={starting}
            agentStatus={agentStatus}
            cameraEnabled={cameraEnabled}
            cameraStatus={cameraStatus}
            onStart={handleStart}
            onStop={handleStop}
            onReconnect={handleReconnect}
            onToggleCamera={handleToggleCamera}
          />
        </section>

        <aside className="side-column">
          <CameraPreview
            videoRef={videoRef}
            cameraEnabled={cameraEnabled}
            cameraStatus={cameraStatus}
            freshness={visualFreshness}
            onToggleCamera={handleToggleCamera}
          />

          <ConversationPanel messages={messages} />
        </aside>
      </main>

      <SessionMetrics sessionId={sessionId} metrics={metrics} />

      <SettingsPanel
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        audioDevices={audioDevices}
        videoDevices={videoDevices}
        selectedAudioDeviceId={selectedAudioDeviceId}
        selectedVideoDeviceId={selectedVideoDeviceId}
        onSelectAudioDevice={handleSelectAudioDevice}
        onSelectVideoDevice={handleSelectVideoDevice}
        connectionStatus={connectionStatus}
        cameraStatus={cameraStatus}
        audioActive={running && connectionStatus === "connected"}
        pipelineMode={metrics.pipelineMode}
        reducedMotion={reducedMotion}
        onToggleReducedMotion={setReducedMotion}
      />
    </div>
  );
}
