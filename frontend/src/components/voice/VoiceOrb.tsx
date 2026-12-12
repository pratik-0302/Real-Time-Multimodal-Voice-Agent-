import type { AgentUiStatus } from "../../state/voiceUiState";

export interface VoiceOrbProps {
  status: AgentUiStatus;
}

export function VoiceOrb({ status }: VoiceOrbProps) {
  return (
    <div className="voice-orb-wrap" data-state={status} aria-hidden="true">
      <div className="voice-orb-halo" />
      <div className="voice-orb-core">
        <div className="voice-orb-inner" />
      </div>
    </div>
  );
}
