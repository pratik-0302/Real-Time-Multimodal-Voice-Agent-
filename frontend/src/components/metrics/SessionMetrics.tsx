import { useState } from "react";
import {
  SessionMetricsSnapshot,
  formatLatencyMs,
  formatSessionIdShort,
} from "../../state/voiceUiState";

export interface SessionMetricsProps {
  sessionId: string | null;
  metrics: SessionMetricsSnapshot;
}

export function SessionMetrics({ sessionId, metrics }: SessionMetricsProps) {
  const [expanded, setExpanded] = useState(false);

  return (
    <section className="card metrics-card" aria-label="Session metrics">
      <button
        type="button"
        className="metrics-toggle"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
        aria-controls="session-metrics-grid"
      >
        <span>Session Performance</span>
        <span className="settings-status-key" style={{ fontSize: "0.78rem" }}>
          {expanded ? "Hide" : "Show"}
        </span>
      </button>

      {expanded && (
        <div id="session-metrics-grid" className="metrics-grid">
          <div className="metric-item">
            <div className="metric-label">TTFAB</div>
            <div className="metric-value">{formatLatencyMs(metrics.ttfabMs)}</div>
          </div>
          <div className="metric-item">
            <div className="metric-label">TTFAS</div>
            <div className="metric-value">{formatLatencyMs(metrics.ttfasMs)}</div>
          </div>
          <div className="metric-item">
            <div className="metric-label">Est. Audible</div>
            <div className="metric-value">{formatLatencyMs(metrics.estAudibleMs)}</div>
          </div>
          <div className="metric-item">
            <div className="metric-label">ASR Finalization</div>
            <div className="metric-value">{formatLatencyMs(metrics.asrFinalizationMs)}</div>
          </div>
          <div className="metric-item">
            <div className="metric-label">LLM TTFT</div>
            <div className="metric-value">{formatLatencyMs(metrics.llmTtftMs)}</div>
          </div>
          <div className="metric-item">
            <div className="metric-label">Session</div>
            <div className="metric-value">{formatSessionIdShort(sessionId)}</div>
          </div>
          <div className="metric-item">
            <div className="metric-label">Pipeline Mode</div>
            <div className="metric-value">{metrics.pipelineMode ?? "—"}</div>
          </div>
        </div>
      )}
    </section>
  );
}
