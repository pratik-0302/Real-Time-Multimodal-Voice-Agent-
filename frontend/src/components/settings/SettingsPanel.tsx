import { useEffect, useRef } from "react";
import {
  CameraStatus,
  ConnectionStatus,
  formatConnectionLabel,
} from "../../state/voiceUiState";

export interface MediaDeviceOption {
  deviceId: string;
  label: string;
}

export interface SettingsPanelProps {
  open: boolean;
  onClose: () => void;
  audioDevices: MediaDeviceOption[];
  videoDevices: MediaDeviceOption[];
  selectedAudioDeviceId: string;
  selectedVideoDeviceId: string;
  onSelectAudioDevice: (deviceId: string) => void;
  onSelectVideoDevice: (deviceId: string) => void;
  connectionStatus: ConnectionStatus;
  cameraStatus: CameraStatus;
  audioActive: boolean;
  pipelineMode: string | null;
  reducedMotion: boolean;
  onToggleReducedMotion: (next: boolean) => void;
}

export function SettingsPanel({
  open,
  onClose,
  audioDevices,
  videoDevices,
  selectedAudioDeviceId,
  selectedVideoDeviceId,
  onSelectAudioDevice,
  onSelectVideoDevice,
  connectionStatus,
  cameraStatus,
  audioActive,
  pipelineMode,
  reducedMotion,
  onToggleReducedMotion,
}: SettingsPanelProps) {
  const panelRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) {
      return;
    }
    const previousFocus = document.activeElement as HTMLElement | null;
    const panel = panelRef.current;
    const focusables = panel
      ? Array.from(
          panel.querySelectorAll<HTMLElement>(
            'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
          )
        ).filter((el) => !el.hasAttribute("disabled"))
      : [];
    focusables[0]?.focus();

    const handleKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        onClose();
        return;
      }
      if (ev.key === "Tab" && focusables.length > 0) {
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (ev.shiftKey && document.activeElement === first) {
          ev.preventDefault();
          last.focus();
        } else if (!ev.shiftKey && document.activeElement === last) {
          ev.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      previousFocus?.focus?.();
    };
  }, [open, onClose]);

  if (!open) {
    return null;
  }

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(ev) => {
        if (ev.target === ev.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        ref={panelRef}
        className="modal-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
      >
        <div className="panel-header">
          <h2 id="settings-modal-title" className="panel-title" style={{ fontSize: "1.05rem" }}>
            Assistant Settings
          </h2>
          <button
            type="button"
            className="btn"
            style={{ padding: "6px 12px", fontSize: "0.8rem" }}
            onClick={onClose}
            aria-label="Close settings"
          >
            Close
          </button>
        </div>

        <div className="settings-group">
          <label htmlFor="mic-device-select" className="settings-label">
            Microphone
          </label>
          <select
            id="mic-device-select"
            className="settings-select"
            value={selectedAudioDeviceId}
            onChange={(ev) => onSelectAudioDevice(ev.target.value)}
          >
            <option value="">System Default Microphone</option>
            {audioDevices.map((dev, idx) => (
              <option key={dev.deviceId} value={dev.deviceId}>
                {dev.label || `Microphone ${idx + 1}`}
              </option>
            ))}
          </select>
        </div>

        <div className="settings-group">
          <label htmlFor="cam-device-select" className="settings-label">
            Camera
          </label>
          <select
            id="cam-device-select"
            className="settings-select"
            value={selectedVideoDeviceId}
            onChange={(ev) => onSelectVideoDevice(ev.target.value)}
          >
            <option value="">System Default Camera</option>
            {videoDevices.map((dev, idx) => (
              <option key={dev.deviceId} value={dev.deviceId}>
                {dev.label || `Camera ${idx + 1}`}
              </option>
            ))}
          </select>
        </div>

        <div className="settings-status-list">
          <div className="settings-status-row">
            <span className="settings-status-key">Connection</span>
            <span className="settings-status-val">
              {formatConnectionLabel(connectionStatus)}
            </span>
          </div>
          <div className="settings-status-row">
            <span className="settings-status-key">Microphone</span>
            <span className="settings-status-val">{audioActive ? "Active" : "Standby"}</span>
          </div>
          <div className="settings-status-row">
            <span className="settings-status-key">Camera</span>
            <span className="settings-status-val">{cameraStatus}</span>
          </div>
          <div className="settings-status-row">
            <span className="settings-status-key">Pipeline Mode</span>
            <span className="settings-status-val">{pipelineMode ?? "—"}</span>
          </div>
          <div className="settings-status-row">
            <span className="settings-status-key">Audio Playback</span>
            <span className="settings-status-val">Web Audio API (PCM streaming)</span>
          </div>
        </div>

        <label className="settings-checkbox-row">
          <span className="settings-label">Reduce motion and orb animations</span>
          <input
            type="checkbox"
            checked={reducedMotion}
            onChange={(ev) => onToggleReducedMotion(ev.target.checked)}
          />
        </label>
      </div>
    </div>
  );
}
