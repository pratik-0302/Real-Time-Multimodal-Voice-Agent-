"""Fixed-capacity audio ring buffer for 256 ms (8-frame) pre-roll storage."""

from collections import deque
from app.audio.packet_parser import AudioPacket

DEFAULT_PREROLL_FRAMES = 8  # 8 * 32 ms = 256 ms


class AudioRingBuffer:
    """Per-session fixed-capacity ring buffer preserving recent audio frames."""

    def __init__(self, capacity: int = DEFAULT_PREROLL_FRAMES) -> None:
        if capacity <= 0:
            raise ValueError(f"Ring buffer capacity must be positive, got {capacity}")
        self._capacity = capacity
        self._buffer: deque[AudioPacket] = deque(maxlen=capacity)

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return len(self._buffer)

    def push(self, frame: AudioPacket) -> None:
        """Append a frame, overwriting the oldest frame when full."""
        self._buffer.append(frame)

    def peek(self) -> list[AudioPacket]:
        """Return buffered frames in chronological order without clearing."""
        return list(self._buffer)

    def flush(self, exclude_sequence: int | None = None) -> list[AudioPacket]:
        """Drain buffered pre-roll frames in order, optionally excluding a sequence."""
        if exclude_sequence is None:
            frames = list(self._buffer)
        else:
            frames = [f for f in self._buffer if f.sequence != exclude_sequence]
        self._buffer.clear()
        return frames

    def clear(self) -> None:
        """Remove all buffered frames."""
        self._buffer.clear()
