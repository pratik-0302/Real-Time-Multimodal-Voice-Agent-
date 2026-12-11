"""Intelligent bounded video frame buffer, binary parser, and sequence validator."""

from collections import deque
from dataclasses import dataclass
import struct
import time

from app.video.frame_signature import (
    FrameSignature,
    FrameSignatureError,
    SimilarityThresholds,
    are_similar,
    calculate_mad,
    compute_frame_signature,
)

VIDEO_HEADER_FORMAT = ">IQHHBBI"  # seq, timestamp_us, width, height, fmt, reserved, len
VIDEO_HEADER_SIZE = struct.calcsize(VIDEO_HEADER_FORMAT)  # 22 bytes
MAX_VIDEO_WIDTH = 1920
MAX_VIDEO_HEIGHT = 1080
MAX_VIDEO_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2 MiB
DEFAULT_VIDEO_RETENTION_US = 5_000_000  # 5 seconds
DEFAULT_MAX_VIDEO_JUMP_US = 10_000_000  # 10 seconds

FORMAT_CODES = {
    1: "image/jpeg",
    2: "image/webp",
}


class VideoPacketError(ValueError):
    """Raised when an incoming binary video frame fails validation."""


@dataclass(frozen=True, slots=True)
class VideoFrame:
    sequence: int
    timestamp_us: int
    width: int
    height: int
    encoding: str
    payload: bytes


@dataclass(frozen=True, slots=True)
class VisualBufferConfig:
    """Configuration for perceptual deduplication, retention, and memory caps."""

    capacity: int = 12
    max_age_us: int = DEFAULT_VIDEO_RETENTION_US
    max_buffer_bytes: int = 4 * 1024 * 1024  # 4 MiB
    similarity_dhash_threshold: int = 4
    similarity_mad_threshold: float = 0.025
    scene_change_mad_threshold: float = 0.08
    max_idle_heartbeat_us: int = 1_500_000  # 1.5 seconds
    recent_compare_count: int = 4

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError(f"Video buffer capacity must be positive, got {self.capacity}")
        if self.max_age_us <= 0:
            raise ValueError(f"max_age_us must be positive, got {self.max_age_us}")
        if self.max_buffer_bytes <= 0:
            raise ValueError(
                f"max_buffer_bytes must be positive, got {self.max_buffer_bytes}"
            )


@dataclass(frozen=True, slots=True)
class RetainedVideoFrame:
    """Retained video frame paired with its perceptual signature and scene-change flag."""

    frame: VideoFrame
    signature: FrameSignature
    is_scene_change: bool = False
    mad_from_prev: float = 0.0


@dataclass(frozen=True, slots=True)
class VideoPushOutcome:
    """Per-push delta counters for cumulative session metric accounting."""

    retained: bool
    evicted: bool
    stale_evicted: int = 0
    capacity_evicted: int = 0
    memory_cap_evicted: int = 0
    redundant_rejected: int = 0
    invalid_rejected: int = 0
    scene_change_detected: int = 0
    signature_ns: int = 0


@dataclass(frozen=True, slots=True)
class FrameSelectionResult:
    """Deterministic utterance-aligned keyframe selection output."""

    frames: list[RetainedVideoFrame]
    reasons: list[str]
    total_candidates: int
    selected_count: int
    requested_start_us: int
    requested_end_us: int
    window_start_us: int
    selection_ns: int


def parse_video_packet(packet: bytes) -> VideoFrame:
    """Parse and validate a binary video packet produced by frameEncoder.ts."""
    if len(packet) < VIDEO_HEADER_SIZE:
        raise VideoPacketError(
            f"Incomplete video header: expected {VIDEO_HEADER_SIZE} bytes, got {len(packet)}"
        )

    sequence, timestamp_us, width, height, fmt_code, reserved, payload_len = (
        struct.unpack(VIDEO_HEADER_FORMAT, packet[:VIDEO_HEADER_SIZE])
    )

    if reserved != 0:
        raise VideoPacketError(f"Non-zero reserved header byte: {reserved}")

    encoding = FORMAT_CODES.get(fmt_code)
    if encoding is None:
        raise VideoPacketError(f"Unsupported video format code: {fmt_code}")

    if width == 0 or height == 0 or width > MAX_VIDEO_WIDTH or height > MAX_VIDEO_HEIGHT:
        raise VideoPacketError(
            f"Invalid frame dimensions: {width}x{height} "
            f"(max {MAX_VIDEO_WIDTH}x{MAX_VIDEO_HEIGHT})"
        )

    if payload_len == 0 or payload_len > MAX_VIDEO_PAYLOAD_BYTES:
        raise VideoPacketError(
            f"Invalid video payload size: {payload_len} bytes "
            f"(max {MAX_VIDEO_PAYLOAD_BYTES})"
        )

    payload = packet[VIDEO_HEADER_SIZE:]
    if len(payload) != payload_len:
        raise VideoPacketError(
            f"Video payload length mismatch: header={payload_len}, actual={len(payload)}"
        )

    return VideoFrame(
        sequence=sequence,
        timestamp_us=timestamp_us,
        width=width,
        height=height,
        encoding=encoding,
        payload=payload,
    )


@dataclass(frozen=True, slots=True)
class VideoSequenceCheck:
    status: str  # "ok" | "gap" | "duplicate" | "out_of_order"
    timestamp_status: str = "ok"  # "ok" | "backwards" | "duplicate" | "large_jump"
    missing_count: int = 0

    @property
    def accepted(self) -> bool:
        """Duplicate, out-of-order, and backwards-timestamp frames are rejected."""
        return (
            self.status in ("ok", "gap")
            and self.timestamp_status in ("ok", "large_jump")
        )


@dataclass
class VideoSequenceValidator:
    """Per-session video sequence and browser-domain timestamp validator."""

    max_timestamp_jump_us: int = DEFAULT_MAX_VIDEO_JUMP_US
    expected_sequence: int = 0
    last_timestamp_us: int | None = None
    gap_count: int = 0
    duplicate_count: int = 0
    out_of_order_count: int = 0
    non_monotonic_count: int = 0

    def reset(self) -> None:
        self.expected_sequence = 0
        self.last_timestamp_us = None

    def validate(self, frame: VideoFrame) -> VideoSequenceCheck:
        ts_status = "ok"
        if self.last_timestamp_us is not None:
            if frame.timestamp_us < self.last_timestamp_us:
                ts_status = "backwards"
                self.non_monotonic_count += 1
            elif frame.timestamp_us == self.last_timestamp_us:
                ts_status = "duplicate"
                self.non_monotonic_count += 1
            elif (frame.timestamp_us - self.last_timestamp_us) > self.max_timestamp_jump_us:
                ts_status = "large_jump"

        if frame.sequence == self.expected_sequence:
            self.expected_sequence += 1
            if ts_status in ("ok", "large_jump"):
                self.last_timestamp_us = frame.timestamp_us
            return VideoSequenceCheck(status="ok", timestamp_status=ts_status)

        if frame.sequence > self.expected_sequence:
            missing = frame.sequence - self.expected_sequence
            self.gap_count += missing
            self.expected_sequence = frame.sequence + 1
            if ts_status in ("ok", "large_jump"):
                self.last_timestamp_us = frame.timestamp_us
            return VideoSequenceCheck(
                status="gap",
                timestamp_status=ts_status,
                missing_count=missing,
            )

        if frame.sequence == self.expected_sequence - 1:
            self.duplicate_count += 1
            return VideoSequenceCheck(status="duplicate", timestamp_status=ts_status)

        self.out_of_order_count += 1
        return VideoSequenceCheck(status="out_of_order", timestamp_status=ts_status)


class VideoFrameBuffer:
    """Per-session intelligent visual buffer with perceptual deduplication and memory caps."""

    def __init__(
        self,
        capacity: int | VisualBufferConfig | None = None,
        max_age_us: int | None = None,
        config: VisualBufferConfig | None = None,
    ) -> None:
        if isinstance(capacity, VisualBufferConfig):
            config = capacity
            capacity = None
        base = config or VisualBufferConfig()
        self._config = VisualBufferConfig(
            capacity=capacity if capacity is not None else base.capacity,
            max_age_us=max_age_us if max_age_us is not None else base.max_age_us,
            max_buffer_bytes=base.max_buffer_bytes,
            similarity_dhash_threshold=base.similarity_dhash_threshold,
            similarity_mad_threshold=base.similarity_mad_threshold,
            scene_change_mad_threshold=base.scene_change_mad_threshold,
            max_idle_heartbeat_us=base.max_idle_heartbeat_us,
            recent_compare_count=base.recent_compare_count,
        )
        self._sim_thresholds = SimilarityThresholds(
            max_dhash_distance=self._config.similarity_dhash_threshold,
            max_mad=self._config.similarity_mad_threshold,
        )
        self._entries: list[RetainedVideoFrame] = []
        self._retained_bytes = 0
        self._stale_evictions = 0
        self._capacity_evictions = 0
        self._memory_cap_evictions = 0
        self._redundant_rejected = 0
        self._invalid_rejected = 0
        self._scene_changes_detected = 0
        self._last_signature_ns = 0
        self._signature_latencies_ns: deque[int] = deque(maxlen=2048)
        self._last_outcome = VideoPushOutcome(retained=False, evicted=False)

    @property
    def last_outcome(self) -> VideoPushOutcome:
        return self._last_outcome

    @property
    def config(self) -> VisualBufferConfig:
        return self._config

    @property
    def capacity(self) -> int:
        return self._config.capacity

    @property
    def retained_bytes(self) -> int:
        return self._retained_bytes

    @property
    def stale_frames_evicted(self) -> int:
        return self._stale_evictions

    @property
    def capacity_evictions(self) -> int:
        return self._capacity_evictions

    @property
    def memory_cap_evictions(self) -> int:
        return self._memory_cap_evictions

    @property
    def redundant_frames_rejected(self) -> int:
        return self._redundant_rejected

    @property
    def invalid_frames_rejected(self) -> int:
        return self._invalid_rejected

    @property
    def scene_changes_detected(self) -> int:
        return self._scene_changes_detected

    @property
    def last_signature_ns(self) -> int:
        return self._last_signature_ns

    @property
    def dropped_count(self) -> int:
        """Backward-compatible eviction counter (excludes redundant rejections)."""
        return self._stale_evictions + self._capacity_evictions + self._memory_cap_evictions

    def __len__(self) -> int:
        return len(self._entries)

    def push(self, frame: VideoFrame) -> bool:
        """Ingest a valid VideoFrame with deduplication, scene-change, and memory caps.

        Returns True if any older retained frame was evicted (stale/capacity/memory).
        """
        cfg = self._config
        payload_size = len(frame.payload)

        # Reject single oversized payload without evicting existing retained frames.
        if payload_size > cfg.max_buffer_bytes:
            self._invalid_rejected += 1
            self._last_outcome = VideoPushOutcome(
                retained=False, evicted=False, invalid_rejected=1
            )
            return False

        # 1. Evict stale frames outside the retention window.
        evicted = False
        stale_delta = 0
        cap_delta = 0
        mem_delta = 0
        cutoff_us = frame.timestamp_us - cfg.max_age_us
        while self._entries and self._entries[0].frame.timestamp_us < cutoff_us:
            removed = self._entries.pop(0)
            self._retained_bytes -= len(removed.frame.payload)
            self._stale_evictions += 1
            stale_delta += 1
            evicted = True

        # 2. Compute perceptual signature safely.
        try:
            signature = compute_frame_signature(frame.payload, frame.encoding)
        except FrameSignatureError:
            self._invalid_rejected += 1
            self._last_outcome = VideoPushOutcome(
                retained=False,
                evicted=evicted,
                stale_evicted=stale_delta,
                invalid_rejected=1,
            )
            return evicted

        self._last_signature_ns = signature.extraction_ns
        self._signature_latencies_ns.append(signature.extraction_ns)

        # 3. Compare against recent retained frames for redundancy and scene changes.
        is_scene_change = False
        mad_from_prev = 0.0
        if self._entries:
            latest_entry = self._entries[-1]
            mad_from_prev = calculate_mad(signature, latest_entry.signature)
            elapsed_us = frame.timestamp_us - latest_entry.frame.timestamp_us

            if mad_from_prev >= cfg.scene_change_mad_threshold:
                is_scene_change = True
                self._scene_changes_detected += 1
            else:
                recent_window = self._entries[-cfg.recent_compare_count :]
                similar_to_recent = any(
                    are_similar(signature, entry.signature, self._sim_thresholds)
                    for entry in recent_window
                )
                if similar_to_recent and elapsed_us < cfg.max_idle_heartbeat_us:
                    self._redundant_rejected += 1
                    self._last_outcome = VideoPushOutcome(
                        retained=False,
                        evicted=evicted,
                        stale_evicted=stale_delta,
                        redundant_rejected=1,
                        signature_ns=signature.extraction_ns,
                    )
                    return evicted

        # 4. Enforce capacity and memory caps, preserving scene-change frames when possible.
        while self._entries and (
            len(self._entries) >= cfg.capacity
            or (self._retained_bytes + payload_size) > cfg.max_buffer_bytes
        ):
            over_memory = (self._retained_bytes + payload_size) > cfg.max_buffer_bytes
            over_capacity = len(self._entries) >= cfg.capacity
            victim_idx = self._select_eviction_index()
            removed = self._entries.pop(victim_idx)
            self._retained_bytes -= len(removed.frame.payload)
            if over_capacity and not over_memory:
                self._capacity_evictions += 1
                cap_delta += 1
            elif over_memory and not over_capacity:
                self._memory_cap_evictions += 1
                mem_delta += 1
            else:
                self._capacity_evictions += 1
                self._memory_cap_evictions += 1
                cap_delta += 1
                mem_delta += 1
            evicted = True

        self._entries.append(
            RetainedVideoFrame(
                frame=frame,
                signature=signature,
                is_scene_change=is_scene_change,
                mad_from_prev=mad_from_prev,
            )
        )
        self._retained_bytes += payload_size
        self._last_outcome = VideoPushOutcome(
            retained=True,
            evicted=evicted,
            stale_evicted=stale_delta,
            capacity_evicted=cap_delta,
            memory_cap_evicted=mem_delta,
            scene_change_detected=1 if is_scene_change else 0,
            signature_ns=signature.extraction_ns,
        )
        return evicted

    def _select_eviction_index(self) -> int:
        """Prefer evicting oldest non-scene-change frame; fall back to oldest frame."""
        for idx, entry in enumerate(self._entries):
            if not entry.is_scene_change:
                return idx
        return 0

    def latest(self) -> VideoFrame | None:
        return self._entries[-1].frame if self._entries else None

    def recent(self, count: int | None = None) -> list[VideoFrame]:
        if count is None or count >= len(self._entries):
            return [e.frame for e in self._entries]
        if count <= 0:
            return []
        return [e.frame for e in self._entries[-count:]]

    def retained_entries(self) -> list[RetainedVideoFrame]:
        return list(self._entries)

    def select_frames(
        self,
        start_timestamp_us: int,
        end_timestamp_us: int,
        max_frames: int = 4,
        pre_context_us: int = 1_000_000,
    ) -> FrameSelectionResult:
        """Deterministically select utterance-aligned keyframes without mutating the buffer."""
        if max_frames <= 0:
            raise ValueError(f"max_frames must be positive, got {max_frames}")
        if pre_context_us < 0:
            raise ValueError(
                f"pre_context_us must be non-negative, got {pre_context_us}"
            )
        if start_timestamp_us < 0 or end_timestamp_us < 0:
            raise ValueError("Timestamps must be non-negative")
        if end_timestamp_us < start_timestamp_us:
            raise ValueError(
                f"end_timestamp_us ({end_timestamp_us}) must be >= "
                f"start_timestamp_us ({start_timestamp_us})"
            )

        t0 = time.perf_counter_ns()
        window_start_us = start_timestamp_us - pre_context_us
        candidates = [
            entry
            for entry in self._entries
            if window_start_us <= entry.frame.timestamp_us <= end_timestamp_us
        ]
        total_candidates = len(candidates)

        if not candidates:
            return FrameSelectionResult(
                frames=[],
                reasons=[],
                total_candidates=0,
                selected_count=0,
                requested_start_us=start_timestamp_us,
                requested_end_us=end_timestamp_us,
                window_start_us=window_start_us,
                selection_ns=time.perf_counter_ns() - t0,
            )

        selected_pairs: list[tuple[RetainedVideoFrame, str]] = []
        selected_seqs: set[int] = set()

        def _is_redundant_with_selected(cand: RetainedVideoFrame) -> bool:
            return any(
                are_similar(cand.signature, sel.signature, self._sim_thresholds)
                for sel, _ in selected_pairs
            )

        scene_changes = [c for c in candidates if c.is_scene_change]
        window_span = max(
            1,
            candidates[-1].frame.timestamp_us - candidates[0].frame.timestamp_us,
        )

        # 1. Prioritize scene-change frames (temporally spread if > max_frames).
        if scene_changes:
            if len(scene_changes) <= max_frames:
                for sc in scene_changes:
                    selected_pairs.append((sc, "scene_change"))
                    selected_seqs.add(sc.frame.sequence)
            else:
                anchor = max(
                    scene_changes,
                    key=lambda c: (c.mad_from_prev, -c.frame.sequence),
                )
                selected_pairs.append((anchor, "scene_change"))
                selected_seqs.add(anchor.frame.sequence)
                while len(selected_pairs) < max_frames:
                    best_sc = max(
                        (c for c in scene_changes if c.frame.sequence not in selected_seqs),
                        key=lambda c: (
                            min(
                                abs(c.frame.timestamp_us - s.frame.timestamp_us)
                                for s, _ in selected_pairs
                            ),
                            c.mad_from_prev,
                            -c.frame.sequence,
                        ),
                    )
                    selected_pairs.append((best_sc, "scene_change"))
                    selected_seqs.add(best_sc.frame.sequence)

        # 2. If no scene changes exist, anchor with the latest candidate (heartbeat/initial).
        if not selected_pairs:
            latest_cand = candidates[-1]
            selected_pairs.append((latest_cand, "heartbeat"))
            selected_seqs.add(latest_cand.frame.sequence)

        # 3. Fill remaining slots ONLY with visually distinct candidates (never pack redundant heartbeats).
        while len(selected_pairs) < max_frames:
            distinct_remaining = [
                c
                for c in candidates
                if c.frame.sequence not in selected_seqs and not _is_redundant_with_selected(c)
            ]
            if not distinct_remaining:
                break

            best_cand: RetainedVideoFrame | None = None
            best_score: tuple[float, int] = (-1.0, 0)

            for cand in distinct_remaining:
                min_mad = min(
                    calculate_mad(cand.signature, sel.signature)
                    for sel, _ in selected_pairs
                )
                min_time_gap = min(
                    abs(cand.frame.timestamp_us - sel.frame.timestamp_us)
                    for sel, _ in selected_pairs
                )
                score = 0.65 * min_mad + 0.35 * (min_time_gap / window_span)
                rank_key = (round(score, 12), -cand.frame.sequence)
                if rank_key > best_score:
                    best_score = rank_key
                    best_cand = cand

            assert best_cand is not None
            selected_pairs.append((best_cand, "visual_diversity"))
            selected_seqs.add(best_cand.frame.sequence)

        selected_pairs.sort(
            key=lambda pair: (pair[0].frame.timestamp_us, pair[0].frame.sequence)
        )
        frames = [pair[0] for pair in selected_pairs]
        reasons = [pair[1] for pair in selected_pairs]
        elapsed_ns = time.perf_counter_ns() - t0

        return FrameSelectionResult(
            frames=frames,
            reasons=reasons,
            total_candidates=total_candidates,
            selected_count=len(frames),
            requested_start_us=start_timestamp_us,
            requested_end_us=end_timestamp_us,
            window_start_us=window_start_us,
            selection_ns=elapsed_ns,
        )

    def clear(self) -> None:
        self._entries.clear()
        self._retained_bytes = 0
        self._stale_evictions = 0
        self._capacity_evictions = 0
        self._memory_cap_evictions = 0
        self._redundant_rejected = 0
        self._invalid_rejected = 0
        self._scene_changes_detected = 0
        self._last_signature_ns = 0
        self._signature_latencies_ns.clear()
