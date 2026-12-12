import type { AgentUiStatus, CameraStatus } from "../../state/voiceUiState";

export interface MicrophoneControlProps {
  running: boolean;
  starting: boolean;
  agentStatus: AgentUiStatus;
  cameraEnabled: boolean;
  cameraStatus: CameraStatus;
  onStart: () => void;
  onStop: () => void;
  onReconnect: () => void;
  onToggleCamera: () => void;
}

export function MicrophoneControl({
  running,
  starting,
  agentStatus,
  cameraEnabled,
  cameraStatus,
  onStart,
  onStop,
  onReconnect,
  onToggleCamera,
}: MicrophoneControlProps) {
  const needsReconnect =
    running && (agentStatus === "connection_lost" || agentStatus === "session_failed");

  return (
    <div className="voice-controls">
      {!running ? (
        <button
          type="button"
          className="btn btn-primary btn-mic-primary"
          onClick={onStart}
          disabled={starting}
        >
          {starting ? "Starting Session…" : "Start Voice Session"}
        </button>
      ) : needsReconnect ? (
        <button
          type="button"
          className="btn btn-primary btn-mic-primary"
          onClick={onReconnect}
          disabled={starting}
        >
          {starting ? "Reconnecting…" : "Reconnect Session"}
        </button>
      ) : (
        <button
          type="button"
          className="btn btn-danger btn-mic-primary"
          onClick={onStop}
          disabled={starting}
        >
          Stop Session
        </button>
      )}

      <button
        type="button"
        className="btn"
        onClick={onToggleCamera}
        disabled={starting || cameraStatus === "requesting"}
        aria-pressed={cameraEnabled}
      >
        {cameraEnabled ? "Disable Camera" : "Enable Camera"}
      </button>
    </div>
  );
}
