import type { AgentUiStatus } from "../../state/voiceUiState";

export interface AudioWaveformProps {
  status: AgentUiStatus;
  active: boolean;
}

const BAR_COUNT = 7;

export function AudioWaveform({ status, active }: AudioWaveformProps) {
  return (
    <div
      className="waveform"
      data-state={status}
      data-active={active ? "true" : "false"}
      aria-hidden="true"
    >
      {Array.from({ length: BAR_COUNT }, (_, idx) => (
        <span key={idx} className="waveform-bar" />
      ))}
    </div>
  );
}
