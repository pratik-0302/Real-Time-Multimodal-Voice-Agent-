"""Unit tests for the 8-frame (256 ms) audio pre-roll ring buffer."""

import struct
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.packet_parser import AudioPacket, EXPECTED_SAMPLES, parse_audio_packet
from app.audio.ring_buffer import AudioRingBuffer, DEFAULT_PREROLL_FRAMES


def _make_frame(seq: int) -> AudioPacket:
    samples = np.full(EXPECTED_SAMPLES, seq, dtype=np.int16)
    pcm = samples.astype("<i2").tobytes()
    header = struct.pack(">IQI", seq, seq * 32_000, len(pcm))
    return parse_audio_packet(header + pcm)


def test_preroll_capacity_and_wraparound() -> None:
    buf = AudioRingBuffer(capacity=DEFAULT_PREROLL_FRAMES)
    assert buf.capacity == 8

    for seq in range(12):
        buf.push(_make_frame(seq))

    assert len(buf) == 8
    flushed = buf.flush()
    assert [f.sequence for f in flushed] == [4, 5, 6, 7, 8, 9, 10, 11]
    assert len(buf) == 0


def test_flush_excludes_current_frame_without_duplication() -> None:
    buf = AudioRingBuffer(capacity=8)
    for seq in range(5):
        buf.push(_make_frame(seq))

    current = _make_frame(4)
    preroll = buf.flush(exclude_sequence=current.sequence)
    assert [f.sequence for f in preroll] == [0, 1, 2, 3]
    assert len(buf) == 0


def test_session_isolation() -> None:
    session_a = AudioRingBuffer(capacity=8)
    session_b = AudioRingBuffer(capacity=8)

    session_a.push(_make_frame(1))
    session_b.push(_make_frame(99))

    assert [f.sequence for f in session_a.peek()] == [1]
    assert [f.sequence for f in session_b.peek()] == [99]


def test_invalid_capacity_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        AudioRingBuffer(capacity=0)
