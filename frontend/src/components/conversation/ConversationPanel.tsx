import { useEffect, useRef } from "react";
import type { ConversationMessage } from "../../state/voiceUiState";

export interface ConversationPanelProps {
  messages: ConversationMessage[];
}

export function ConversationPanel({ messages }: ConversationPanelProps) {
  const listRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = listRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages]);

  return (
    <section className="card conversation-card" aria-label="Conversation transcript">
      <div className="conversation-header">
        <h2 className="panel-title">Conversation</h2>
        <span className="settings-status-key" style={{ fontSize: "0.78rem" }}>
          {messages.length === 0
            ? "No turns yet"
            : `${messages.length} ${messages.length === 1 ? "message" : "messages"}`}
        </span>
      </div>

      <div
        ref={listRef}
        className="conversation-list"
        aria-live="polite"
        aria-relevant="additions text"
      >
        {messages.length === 0 ? (
          <p className="conversation-empty">
            Start a voice session and speak naturally. Your live transcript and assistant
            responses will appear here.
          </p>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className="message-row"
              data-role={msg.role}
              data-status={msg.status}
            >
              <div className="message-meta">
                <span>{msg.role === "user" ? "You" : "Assistant"}</span>
                {msg.status === "partial" && <span>· listening</span>}
                {msg.status === "streaming" && <span>· responding</span>}
                {msg.status === "cancelled" && <span>· interrupted</span>}
              </div>
              <div className="message-bubble">{msg.text}</div>
            </div>
          ))
        )}
      </div>
    </section>
  );
}
