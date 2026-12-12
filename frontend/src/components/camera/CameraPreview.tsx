import type { RefObject } from "react";
import {
  CameraStatus,
  VisualContextFreshness,
  formatVisualFreshnessLabel,
} from "../../state/voiceUiState";

export interface CameraPreviewProps {
  videoRef: RefObject<HTMLVideoElement | null>;
  cameraEnabled: boolean;
  cameraStatus: CameraStatus;
  freshness: VisualContextFreshness;
  onToggleCamera: () => void;
}

export function CameraPreview({
  videoRef,
  cameraEnabled,
  cameraStatus,
  freshness,
  onToggleCamera,
}: CameraPreviewProps) {
  const showVideo = cameraEnabled && cameraStatus === "active";

  return (
    <section className="card camera-card" aria-label="Camera preview">
      <div className="panel-header">
        <h2 className="panel-title">Camera Preview</h2>
        <span className="freshness-badge" data-freshness={freshness}>
          {formatVisualFreshnessLabel(freshness)}
        </span>
      </div>

      <div className="camera-frame-box">
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          className={`camera-video${showVideo ? "" : " is-hidden"}`}
        />

        {!showVideo && (
          <div className="camera-placeholder">
            {cameraStatus === "denied" && (
              <span>Camera permission was denied. Audio-only mode remains active.</span>
            )}
            {cameraStatus === "unavailable" && (
              <span>No camera device is available. Audio-only mode remains active.</span>
            )}
            {cameraStatus === "requesting" && <span>Requesting camera access…</span>}
            {(cameraStatus === "off" || (cameraStatus === "active" && !cameraEnabled)) && (
              <span>Camera is off. Enable camera to share visual context.</span>
            )}
          </div>
        )}
      </div>

      <div className="panel-header">
        <span className="settings-status-key" style={{ fontSize: "0.78rem" }}>
          {cameraStatus === "active"
            ? "Live visual context enabled"
            : "Visual context paused"}
        </span>
        <button
          type="button"
          className="btn"
          style={{ padding: "5px 12px", fontSize: "0.78rem" }}
          onClick={onToggleCamera}
          disabled={cameraStatus === "requesting"}
        >
          {cameraEnabled ? "Turn Off" : "Turn On"}
        </button>
      </div>
    </section>
  );
}
