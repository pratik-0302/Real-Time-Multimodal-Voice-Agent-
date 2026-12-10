"""Unit tests for bounded utterance queue, spill buffer, hard overflow, and exact-once delivery."""

import struct
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.packet_parser import AudioPacket, EXPECTED_SAMPLES, parse_audio_packet
from app.audio.state_machine import SpeechStateMachine
from app.audio.vad import EnergyVAD
from app.monitoring.metrics import SessionMetrics
from app.playback.playback_state import PlaybackStateManager
from app.session import (
    MAX_UTTERANCE_SPILL,
    SessionState,
    UtteranceBuffer,
    UtteranceQueueFullError,
)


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
        popped.frames.clear()

    assert delivered_ids == list(range(1, 106))
    assert buf.queue.qsize() == 0
    assert len(buf.recent_metadata) == 16
    assert metrics.completed_utterances_count == 105
    assert metrics.utterance_overflow_count == 0
    assert metrics.utterance_hard_overflow_count == 0


def test_spill_buffer_fills_and_hard_overflow_preserves_all_fifo_without_double_count() -> None:
    assert MAX_UTTERANCE_SPILL == 4
    buf = UtteranceBuffer(session_id="session_test", queue_maxsize=2)
    session = SessionState(
        session_id="session_test",
        created_at_ns=1,
        vad_mode="energy",
        vad=EnergyVAD(),
        state_machine=SpeechStateMachine(),
        playback=PlaybackStateManager(),
        utterance_buffer=buf,
    )

    # 1, 2 fill the main queue (maxsize=2).
    for i in range(2):
        buf.start([_make_frame(i)], preroll_frames=0)
        buf.finish("hangover_complete", metrics=session.metrics)

    assert session.metrics.completed_utterances_count == 2
    assert session.metrics.utterance_overflow_count == 0

    # 3, 4, 5, 6 fill the spill buffer (MAX_UTTERANCE_SPILL=4) without evicting earlier entries.
    for i in range(2, 6):
        buf.start([_make_frame(i)], preroll_frames=0)
        with pytest.raises(UtteranceQueueFullError) as exc_info:
            buf.finish("hangover_complete", metrics=session.metrics)
        assert exc_info.value.hard_overflow is False

    assert len(buf.overflow_spill) == 4
    assert [u.utterance_id for u in buf.overflow_spill] == [3, 4, 5, 6]
    assert session.metrics.utterance_overflow_count == 4
    assert session.metrics.utterance_hard_overflow_count == 0

    # 7 triggers hard overflow: spill[0..3] must NOT be evicted, and 7 is preserved.
    buf.start([_make_frame(6)], preroll_frames=0)
    buf.mark_incomplete()
    with pytest.raises(UtteranceQueueFullError) as hard_exc:
        buf.finish("sequence_gap", metrics=session.metrics)
    assert hard_exc.value.hard_overflow is True
    assert [u.utterance_id for u in buf.overflow_spill] == [3, 4, 5, 6]
    assert buf.hard_overflow_utterance is not None
    assert buf.hard_overflow_utterance.utterance_id == 7
    assert buf.hard_overflow_utterance.incomplete is True
    assert session.metrics.utterance_overflow_count == 5
    assert session.metrics.utterance_hard_overflow_count == 1

    # Draining via consume_utterance_nowait delivers all 7 utterances in exact FIFO order.
    drained_ids: list[int] = []
    while True:
        utt = session.consume_utterance_nowait()
        if utt is None:
            break
        drained_ids.append(utt.utterance_id)
        utt.frames.clear()

    assert drained_ids == [1, 2, 3, 4, 5, 6, 7]
    assert session.metrics.completed_utterances_count == 7
    assert len(buf.overflow_spill) == 0
    assert buf.hard_overflow_utterance is None
