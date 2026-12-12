"""Per-session and aggregate latency and reliability metrics."""

from collections import deque
from dataclasses import dataclass, field
import statistics


def summarize_ns_to_ms(samples_ns: list[int]) -> dict[str, float]:
    """Return median, p95, p99, and max latency in milliseconds."""
    if not samples_ns:
        return {
            "count": 0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }

    ordered = sorted(samples_ns)
    n = len(ordered)
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    p99_idx = min(n - 1, int(0.99 * (n - 1)))
    return {
        "count": n,
        "median_ms": round(statistics.median(ordered) / 1_000_000.0, 4),
        "p95_ms": round(ordered[p95_idx] / 1_000_000.0, 4),
        "p99_ms": round(ordered[p99_idx] / 1_000_000.0, 4),
        "max_ms": round(ordered[-1] / 1_000_000.0, 4),
    }


@dataclass
class SessionMetrics:
    """Isolated runtime metrics for a single streaming session."""

    audio_packets_received: int = 0
    audio_sequence_gaps: int = 0
    audio_duplicates: int = 0
    audio_out_of_order: int = 0
    audio_non_monotonic_timestamps: int = 0
    audio_overflow_count: int = 0
    audio_queue_depth: int = 0
    audio_max_queue_depth: int = 0
    utterance_queue_depth: int = 0
    utterance_max_queue_depth: int = 0
    utterance_overflow_count: int = 0
    utterance_hard_overflow_count: int = 0
    completed_utterances_count: int = 0
    outgoing_ws_queue_depth: int = 0
    outgoing_ws_dropped_count: int = 0
    critical_event_overflow_count: int = 0
    consumer_error_count: int = 0
    unexpected_consumer_exit_count: int = 0
    video_frames_received: int = 0
    video_frames_retained: int = 0
    video_buffer_memory_bytes: int = 0
    video_frames_dropped: int = 0
    video_redundant_frames_rejected: int = 0
    video_stale_frames_evicted: int = 0
    video_capacity_evictions: int = 0
    video_memory_cap_evictions: int = 0
    video_scene_changes_detected: int = 0
    video_invalid_frames_rejected: int = 0
    video_sequence_gaps: int = 0
    video_non_monotonic_timestamps: int = 0
    video_selection_calls: int = 0
    video_selection_candidates_total: int = 0
    video_frames_selected: int = 0
    video_empty_selections: int = 0
    speech_start_count: int = 0
    speech_end_count: int = 0
    short_utterances_rejected: int = 0
    barge_in_count: int = 0
    binary_audio_queue_depth: int = 0
    binary_audio_queue_bytes: int = 0
    binary_audio_backpressure_waits: int = 0
    binary_audio_saturation_cancellations: int = 0
    inference_turns_started: int = 0
    inference_turns_completed: int = 0
    inference_turns_cancelled: int = 0
    inference_errors: int = 0
    visual_refresh_success_count: int = 0
    visual_refresh_failure_count: int = 0
    visual_refresh_stale_discarded_count: int = 0
    visual_refresh_duplicate_skipped_count: int = 0
    visual_context_fresh_turns: int = 0
    visual_context_stale_turns: int = 0
    visual_context_unavailable_turns: int = 0
    visual_context_injected_turns: int = 0
    vad_inference_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    audio_queue_wait_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    video_signature_extraction_ns: deque[int] = field(
        default_factory=lambda: deque(maxlen=2048)
    )
    video_selection_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    vlm_ttft_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    vlm_first_sentence_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    vlm_total_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    tts_ttfb_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    tts_synthesis_ttfb_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    utterance_dispatch_wait_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    audio_ws_queue_wait_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    ws_binary_send_ns: deque[int] = field(default_factory=lambda: deque(maxlen=2048))
    pipeline_first_audio_enqueue_ns: deque[int] = field(
        default_factory=lambda: deque(maxlen=2048)
    )
    visual_refresh_duration_ns: deque[int] = field(
        default_factory=lambda: deque(maxlen=2048)
    )
    visual_turn_wait_ns: deque[int] = field(
        default_factory=lambda: deque(maxlen=2048)
    )
    visual_context_age_ns: deque[int] = field(
        default_factory=lambda: deque(maxlen=2048)
    )
    turn_stage_traces: deque[dict[str, object]] = field(
        default_factory=lambda: deque(maxlen=32)
    )

    def record_vad_ns(self, duration_ns: int) -> None:
        self.vad_inference_ns.append(duration_ns)

    def record_visual_refresh_ns(self, duration_ns: int) -> None:
        if duration_ns >= 0:
            self.visual_refresh_duration_ns.append(duration_ns)

    def record_visual_turn_outcome(
        self,
        *,
        is_fresh: bool,
        has_entry: bool,
        age_ms: float | None,
        wait_ms: float,
        injected: bool | None = None,
    ) -> None:
        effectively_delivered = is_fresh if injected is None else (is_fresh and injected)
        if has_entry and effectively_delivered:
            self.visual_context_fresh_turns += 1
        elif has_entry:
            self.visual_context_stale_turns += 1
        else:
            self.visual_context_unavailable_turns += 1
        if injected:
            self.visual_context_injected_turns += 1
        if age_ms is not None and age_ms >= 0:
            self.visual_context_age_ns.append(int(round(age_ms * 1_000_000)))
        if wait_ms >= 0:
            self.visual_turn_wait_ns.append(int(round(wait_ms * 1_000_000)))

    def record_video_signature_ns(self, duration_ns: int) -> None:
        if duration_ns > 0:
            self.video_signature_extraction_ns.append(duration_ns)

    def record_video_selection(
        self, candidates: int, selected: int, duration_ns: int
    ) -> None:
        self.video_selection_calls += 1
        self.video_selection_candidates_total += candidates
        self.video_frames_selected += selected
        if selected == 0:
            self.video_empty_selections += 1
        if duration_ns >= 0:
            self.video_selection_ns.append(duration_ns)

    def record_queue_wait_ns(self, duration_ns: int) -> None:
        self.audio_queue_wait_ns.append(duration_ns)

    def update_queue_depth(self, depth: int) -> None:
        self.audio_queue_depth = depth
        if depth > self.audio_max_queue_depth:
            self.audio_max_queue_depth = depth

    def update_utterance_queue_depth(self, depth: int) -> None:
        self.utterance_queue_depth = depth
        if depth > self.utterance_max_queue_depth:
            self.utterance_max_queue_depth = depth

    def to_dict(self) -> dict[str, object]:
        return {
            "audio_packets_received": self.audio_packets_received,
            "audio_sequence_gaps": self.audio_sequence_gaps,
            "audio_duplicates": self.audio_duplicates,
            "audio_out_of_order": self.audio_out_of_order,
            "audio_non_monotonic_timestamps": self.audio_non_monotonic_timestamps,
            "audio_overflow_count": self.audio_overflow_count,
            "audio_queue_depth": self.audio_queue_depth,
            "audio_max_queue_depth": self.audio_max_queue_depth,
            "utterance_queue_depth": self.utterance_queue_depth,
            "utterance_max_queue_depth": self.utterance_max_queue_depth,
            "utterance_overflow_count": self.utterance_overflow_count,
            "utterance_hard_overflow_count": self.utterance_hard_overflow_count,
            "completed_utterances_count": self.completed_utterances_count,
            "outgoing_ws_queue_depth": self.outgoing_ws_queue_depth,
            "outgoing_ws_dropped_count": self.outgoing_ws_dropped_count,
            "critical_event_overflow_count": self.critical_event_overflow_count,
            "consumer_error_count": self.consumer_error_count,
            "unexpected_consumer_exit_count": self.unexpected_consumer_exit_count,
            "video_frames_received": self.video_frames_received,
            "video_frames_retained": self.video_frames_retained,
            "video_buffer_memory_bytes": self.video_buffer_memory_bytes,
            "video_frames_dropped": self.video_frames_dropped,
            "video_redundant_frames_rejected": self.video_redundant_frames_rejected,
            "video_stale_frames_evicted": self.video_stale_frames_evicted,
            "video_capacity_evictions": self.video_capacity_evictions,
            "video_memory_cap_evictions": self.video_memory_cap_evictions,
            "video_scene_changes_detected": self.video_scene_changes_detected,
            "video_invalid_frames_rejected": self.video_invalid_frames_rejected,
            "video_sequence_gaps": self.video_sequence_gaps,
            "video_non_monotonic_timestamps": self.video_non_monotonic_timestamps,
            "video_selection_calls": self.video_selection_calls,
            "video_selection_candidates_total": self.video_selection_candidates_total,
            "video_frames_selected": self.video_frames_selected,
            "video_empty_selections": self.video_empty_selections,
            "speech_start_count": self.speech_start_count,
            "speech_end_count": self.speech_end_count,
            "short_utterances_rejected": self.short_utterances_rejected,
            "barge_in_count": self.barge_in_count,
            "binary_audio_queue_depth": self.binary_audio_queue_depth,
            "binary_audio_queue_bytes": self.binary_audio_queue_bytes,
            "binary_audio_backpressure_waits": self.binary_audio_backpressure_waits,
            "binary_audio_saturation_cancellations": self.binary_audio_saturation_cancellations,
            "inference_turns_started": self.inference_turns_started,
            "inference_turns_completed": self.inference_turns_completed,
            "inference_turns_cancelled": self.inference_turns_cancelled,
            "inference_errors": self.inference_errors,
            "vad_inference": summarize_ns_to_ms(list(self.vad_inference_ns)),
            "audio_queue_wait": summarize_ns_to_ms(list(self.audio_queue_wait_ns)),
            "video_signature_extraction": summarize_ns_to_ms(
                list(self.video_signature_extraction_ns)
            ),
            "video_selection": summarize_ns_to_ms(list(self.video_selection_ns)),
            "vlm_ttft": summarize_ns_to_ms(list(self.vlm_ttft_ns)),
            "vlm_first_sentence": summarize_ns_to_ms(list(self.vlm_first_sentence_ns)),
            "vlm_total": summarize_ns_to_ms(list(self.vlm_total_ns)),
            "tts_ttfb": summarize_ns_to_ms(list(self.tts_ttfb_ns)),
            "tts_synthesis_ttfb": summarize_ns_to_ms(list(self.tts_synthesis_ttfb_ns)),
            "utterance_dispatch_wait": summarize_ns_to_ms(
                list(self.utterance_dispatch_wait_ns)
            ),
            "audio_ws_queue_wait": summarize_ns_to_ms(list(self.audio_ws_queue_wait_ns)),
            "ws_binary_send": summarize_ns_to_ms(list(self.ws_binary_send_ns)),
            "pipeline_first_audio_enqueue": summarize_ns_to_ms(
                list(self.pipeline_first_audio_enqueue_ns)
            ),
            "visual_refresh_success_count": self.visual_refresh_success_count,
            "visual_refresh_failure_count": self.visual_refresh_failure_count,
            "visual_refresh_stale_discarded_count": self.visual_refresh_stale_discarded_count,
            "visual_refresh_duplicate_skipped_count": self.visual_refresh_duplicate_skipped_count,
            "visual_refresh_duration_ms": summarize_ns_to_ms(
                list(self.visual_refresh_duration_ns)
            ),
            "visual_turn_wait_ms": summarize_ns_to_ms(list(self.visual_turn_wait_ns)),
            "visual_context_age_ms": summarize_ns_to_ms(list(self.visual_context_age_ns)),
            "visual_context_freshness": {
                "fresh_turns": self.visual_context_fresh_turns,
                "stale_turns": self.visual_context_stale_turns,
                "unavailable_turns": self.visual_context_unavailable_turns,
                "injected_turns": self.visual_context_injected_turns,
            },
            "turn_stage_traces": list(self.turn_stage_traces),
        }
