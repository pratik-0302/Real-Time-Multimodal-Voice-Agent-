"""Per-session and aggregate latency and reliability metrics."""

from collections import deque
from dataclasses import dataclass, field
import statistics


def summarize_ns_to_ms(samples_ns: list[int]) -> dict[str, float]:
    """Return median, p95, and max latency in milliseconds."""
    if not samples_ns:
        return {"count": 0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}

    ordered = sorted(samples_ns)
    n = len(ordered)
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    return {
        "count": n,
        "median_ms": round(statistics.median(ordered) / 1_000_000.0, 4),
        "p95_ms": round(ordered[p95_idx] / 1_000_000.0, 4),
        "max_ms": round(ordered[-1] / 1_000_000.0, 4),
    }


@dataclass
class SessionMetrics:
    """Isolated runtime metrics for a single streaming session."""

    audio_packets_received: int = 0
    audio_sequence_gaps: int = 0
    audio_non_monotonic_timestamps: int = 0
    audio_overflow_count: int = 0
    audio_queue_depth: int = 0
    audio_max_queue_depth: int = 0
    video_frames_received: int = 0
    video_frames_dropped: int = 0
    speech_start_count: int = 0
    speech_end_count: int = 0
    barge_in_count: int = 0
    vad_inference_ns: deque[int] = field(
        default_factory=lambda: deque(maxlen=2048)
    )

    def record_vad_ns(self, duration_ns: int) -> None:
        self.vad_inference_ns.append(duration_ns)

    def update_queue_depth(self, depth: int) -> None:
        self.audio_queue_depth = depth
        if depth > self.audio_max_queue_depth:
            self.audio_max_queue_depth = depth

    def to_dict(self) -> dict[str, object]:
        return {
            "audio_packets_received": self.audio_packets_received,
            "audio_sequence_gaps": self.audio_sequence_gaps,
            "audio_non_monotonic_timestamps": self.audio_non_monotonic_timestamps,
            "audio_overflow_count": self.audio_overflow_count,
            "audio_queue_depth": self.audio_queue_depth,
            "audio_max_queue_depth": self.audio_max_queue_depth,
            "video_frames_received": self.video_frames_received,
            "video_frames_dropped": self.video_frames_dropped,
            "speech_start_count": self.speech_start_count,
            "speech_end_count": self.speech_end_count,
            "barge_in_count": self.barge_in_count,
            "vad_inference": summarize_ns_to_ms(list(self.vad_inference_ns)),
        }
