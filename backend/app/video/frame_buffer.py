"""Bounded circular video frame buffer and binary video packet parser."""

from collections import deque
from dataclasses import dataclass
import struct

VIDEO_HEADER_FORMAT = ">IQHHBBI"  # seq, timestamp_us, width, height, fmt, reserved, len
VIDEO_HEADER_SIZE = struct.calcsize(VIDEO_HEADER_FORMAT)  # 22 bytes
MAX_VIDEO_WIDTH = 1920
MAX_VIDEO_HEIGHT = 1080
MAX_VIDEO_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2 MiB
DEFAULT_VIDEO_RETENTION_US = 5_000_000  # 5 seconds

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


class VideoFrameBuffer:
    """Per-session bounded circular buffer with capacity and time-window retention."""

    def __init__(
        self,
        capacity: int = 10,
        max_age_us: int = DEFAULT_VIDEO_RETENTION_US,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"Video buffer capacity must be positive, got {capacity}")
        if max_age_us <= 0:
            raise ValueError(f"max_age_us must be positive, got {max_age_us}")
        self._capacity = capacity
        self._max_age_us = max_age_us
        self._frames: deque[VideoFrame] = deque(maxlen=capacity)
        self._dropped_count = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def __len__(self) -> int:
        return len(self._frames)

    def push(self, frame: VideoFrame) -> bool:
        """Append frame, evicting expired or oldest frames. Returns True if any were evicted."""
        evicted = False
        cutoff_us = frame.timestamp_us - self._max_age_us
        while self._frames and self._frames[0].timestamp_us < cutoff_us:
            self._frames.popleft()
            self._dropped_count += 1
            evicted = True

        if len(self._frames) == self._capacity:
            self._dropped_count += 1
            evicted = True

        self._frames.append(frame)
        return evicted

    def latest(self) -> VideoFrame | None:
        return self._frames[-1] if self._frames else None

    def recent(self, count: int | None = None) -> list[VideoFrame]:
        if count is None or count >= len(self._frames):
            return list(self._frames)
        if count <= 0:
            return []
        return list(self._frames)[-count:]

    def clear(self) -> None:
        self._frames.clear()
