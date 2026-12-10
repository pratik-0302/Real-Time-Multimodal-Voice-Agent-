"""Bounded circular video frame buffer and binary video packet parser."""

from collections import deque
from dataclasses import dataclass
import struct

VIDEO_HEADER_FORMAT = ">IQHHBBI"  # seq, timestamp_us, width, height, fmt, reserved, len
VIDEO_HEADER_SIZE = struct.calcsize(VIDEO_HEADER_FORMAT)  # 22 bytes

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

    sequence, timestamp_us, width, height, fmt_code, _reserved, payload_len = (
        struct.unpack(VIDEO_HEADER_FORMAT, packet[:VIDEO_HEADER_SIZE])
    )

    encoding = FORMAT_CODES.get(fmt_code)
    if encoding is None:
        raise VideoPacketError(f"Unsupported video format code: {fmt_code}")

    if width == 0 or height == 0:
        raise VideoPacketError(f"Invalid frame dimensions: {width}x{height}")

    payload = packet[VIDEO_HEADER_SIZE:]
    if len(payload) != payload_len or payload_len == 0:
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
    """Per-session bounded circular buffer retaining the latest webcam frames."""

    def __init__(self, capacity: int = 10) -> None:
        if capacity <= 0:
            raise ValueError(f"Video buffer capacity must be positive, got {capacity}")
        self._capacity = capacity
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
        """Append frame, evicting the oldest if full. Returns True if an old frame was dropped."""
        dropped = len(self._frames) == self._capacity
        if dropped:
            self._dropped_count += 1
        self._frames.append(frame)
        return dropped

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
