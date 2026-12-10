"""Unit tests for bounded utterance queue, exact-once delivery, and overflow."""

import struct
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.packet_parser import AudioPacket, EXPECTED_SAMPLES, parse_audio_packet
from app.monitoring.metrics import SessionMetrics
from app.session import UtteranceBuffer, UtteranceQueueFullError


def _make_frame(seq: int) -> AudioPacket:
    pcm = np.full(EXPECTED_SAMPLES, seq % 1000, dtype="<i2").tobytes()
    header = struct.pack(">IQI", seq, (seq + 1) * 32_000, len(pcm))
    return parse_audio_packet(header + pcm)


def test_105_utterances_bounded_memory_and_exact_once_delivery() -> None:
    buf = UtteranceBuffer(session_id="session_test", queue_maxsize=8, history_maxlen=16)
    metrics = SessionMetrics()
    delivered_ids: list[int] = []

    for i in range(105):
        buf.start([_make_frame(i * 2), _make_frame(i * 2 + 1)], preroll_frames=1)
        utt = buf.finish("hangover_complete", metrics=metrics)
        assert utt is not None
        assert utt.sample_rate == 16000
        assert utt.encoding == "pcm_s16le"
        assert utt.incomplete is False

        popped = buf.queue.get_nowait()
        buf.queue.task_done()
        delivered_ids.append(popped.utterance_id)
        popped.frames.clear()  # Release audio data after consumption

    assert delivered_ids == list(range(1, 106))
    assert buf.queue.qsize() == 0
    assert len(buf.recent_metadata) == 16
    assert metrics.completed_utterances_count == 105
    assert metrics.utterance_overflow_count == 0


def test_utterance_queue_full_raises_and_tracks_overflow() -> None:
    buf = UtteranceBuffer(session_id="session_test", queue_maxsize=2)
    metrics = SessionMetrics()

    buf.start([_make_frame(0)], preroll_frames=0)
    buf.finish("hangover_complete", metrics=metrics)
    buf.start([_make_frame(1)], preroll_frames=0)
    buf.finish("hangover_complete", metrics=metrics)

    buf.start([_make_frame(2)], preroll_frames=0)
    buf.mark_incomplete()
    with pytest.raises(UtteranceQueueFullError, match="Utterance queue full"):
        buf.finish("sequence_gap", metrics=metrics)

    assert metrics.utterance_overflow_count == 1
    assert buf.recent_metadata[-1]["incomplete"] is True
    assert buf.recent_metadata[-1]["reason"] == "sequence_gap"

    # Overflowed utterance is preserved in overflow_spill and drains when space opens.
    assert len(buf.overflow_spill) == 1
    popped = buf.queue.get_nowait()
    buf.queue.task_done()
    assert popped.utterance_id == 1
    buf._drain_spill_into_queue()
    assert len(buf.overflow_spill) == 0
    assert buf.queue.qsize() == 2
