"""Unit tests for the four-state speech state machine and segmentation behavior."""

import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.packet_parser import AudioPacket, EXPECTED_SAMPLES, parse_audio_packet
from app.audio.state_machine import (
    LEGACY_VAD_CONFIG,
    SpeechState,
    SpeechStateMachine,
    VADConfig,
)
from app.audio.vad import EnergyVAD


def _frame(seq: int, amplitude: int = 0) -> AudioPacket:
    pcm = np.full(EXPECTED_SAMPLES, amplitude, dtype="<i2").tobytes()
    header = struct.pack(">IQI", seq, seq * 32_000, len(pcm))
    return parse_audio_packet(header + pcm)


def test_noise_spike_rejected_and_three_frames_trigger_speech_start() -> None:
    sm = SpeechStateMachine(VADConfig(normal_confirm_frames=3))

    r0 = sm.process_frame(_frame(0), 0.9)
    r1 = sm.process_frame(_frame(1), 0.1)
    assert r0.state == SpeechState.SILENCE
    assert r1.state == SpeechState.SILENCE

    assert sm.process_frame(_frame(2), 0.7).state == SpeechState.SILENCE
    assert sm.process_frame(_frame(3), 0.8).state == SpeechState.SILENCE
    r4 = sm.process_frame(_frame(4), 0.8)

    assert r4.state == SpeechState.SPEECH_START
    assert r4.emitted_events == ["speech_start"]
    assert [f.sequence for f in r4.forwarded_frames] == [0, 1, 2, 3, 4]
    assert sm.state == SpeechState.SPEAKING


def test_hangover_completion_and_cancellation_on_resumed_speech() -> None:
    sm = SpeechStateMachine(
        VADConfig(normal_confirm_frames=2, hangover_frames=8, min_utterance_ms=0)
    )

    sm.process_frame(_frame(0), 0.8)
    sm.process_frame(_frame(1), 0.8)
    assert sm.state == SpeechState.SPEAKING

    # 7 silent frames (224 ms) stay in ENDPOINT_PENDING, then speech resumes -> cancels hangover.
    for seq in range(2, 9):
        assert sm.process_frame(_frame(seq), 0.1).state == SpeechState.ENDPOINT_PENDING
    resumed = sm.process_frame(_frame(9), 0.6)
    assert resumed.state == SpeechState.SPEAKING

    # 8 consecutive frames (256 ms) below exit_threshold emit speech_end.
    for seq in range(10, 17):
        assert sm.process_frame(_frame(seq), 0.1).state == SpeechState.ENDPOINT_PENDING
    ended = sm.process_frame(_frame(17), 0.1)
    assert ended.state == SpeechState.SPEECH_END
    assert ended.emitted_events == ["speech_end"]
    assert ended.end_reason == "hangover_complete"
    assert sm.state == SpeechState.SILENCE


def test_continuous_speech_with_100_to_250ms_pauses_stays_single_utterance() -> None:
    # 7 voiced (224 ms) + 6 silent (192 ms pause) + 7 voiced (224 ms) + 8 silent (256 ms end)
    probs = [0.8] * 7 + [0.1] * 6 + [0.8] * 7 + [0.1] * 8

    legacy_sm = SpeechStateMachine(LEGACY_VAD_CONFIG)
    legacy_ends = [
        legacy_sm.process_frame(_frame(i), p)
        for i, p in enumerate(probs)
    ]
    assert sum(1 for r in legacy_ends if "speech_end" in r.emitted_events) == 2

    new_sm = SpeechStateMachine(VADConfig())
    new_ends = [
        new_sm.process_frame(_frame(i), p)
        for i, p in enumerate(probs)
    ]
    assert sum(1 for r in new_ends if "speech_end" in r.emitted_events) == 1


def test_short_background_noise_burst_rejected_and_state_remains_clean() -> None:
    vad = EnergyVAD(scale_rms=0.05)
    sm = SpeechStateMachine(VADConfig())

    # Mild noise burst (RMS ~0.026 -> prob ~0.52) stays below 0.55 entry threshold.
    for seq in range(5):
        pkt = _frame(seq, amplitude=850)
        res = sm.process_frame(pkt, vad.predict(pkt.samples_float32).probability)
        assert res.state == SpeechState.SILENCE

    # Louder 4-frame impulse (128 ms < 200 ms) followed by 8 silent frames is rejected.
    events: list[str] = []
    for seq in range(5, 9):
        pkt = _frame(seq, amplitude=2500)
        res = sm.process_frame(pkt, vad.predict(pkt.samples_float32).probability)
        events.extend(res.emitted_events)
    for seq in range(9, 17):
        pkt = _frame(seq, amplitude=0)
        res = sm.process_frame(pkt, vad.predict(pkt.samples_float32).probability)
        events.extend(res.emitted_events)

    assert "speech_start" in events
    assert "short_utterance_rejected" in events
    assert "speech_end" not in events
    assert sm.state == SpeechState.SILENCE

    # Subsequent genuine short speech (7 voiced frames = 224 ms >= 200 ms) succeeds cleanly.
    follow_events: list[str] = []
    for seq in range(17, 24):
        pkt = _frame(seq, amplitude=3000)
        res = sm.process_frame(pkt, vad.predict(pkt.samples_float32).probability)
        follow_events.extend(res.emitted_events)
    for seq in range(24, 32):
        pkt = _frame(seq, amplitude=0)
        res = sm.process_frame(pkt, vad.predict(pkt.samples_float32).probability)
        follow_events.extend(res.emitted_events)

    assert follow_events == ["speech_start", "speech_end"]


def test_fast_two_frame_barge_in_while_ai_playing() -> None:
    sm = SpeechStateMachine(VADConfig())

    sm.process_frame(_frame(0), 0.75, is_ai_playing=True)
    res = sm.process_frame(_frame(1), 0.75, is_ai_playing=True)

    assert res.state == SpeechState.SPEECH_START
    assert res.emitted_events == ["speech_start", "barge_in"]
    assert [f.sequence for f in res.forwarded_frames] == [0, 1]


def test_max_utterance_duration_excludes_preroll_frames() -> None:
    sm = SpeechStateMachine(
        VADConfig(normal_confirm_frames=1, preroll_frames=4, max_utterance_frames=3)
    )

    for seq in range(4):
        assert sm.process_frame(_frame(seq), 0.1).state == SpeechState.SILENCE

    start = sm.process_frame(_frame(4), 0.9)
    assert start.state == SpeechState.SPEECH_START
    assert len(start.forwarded_frames) == 4

    assert sm.process_frame(_frame(5), 0.9).state == SpeechState.SPEAKING

    ended = sm.process_frame(_frame(6), 0.9)
    assert ended.state == SpeechState.SPEECH_END
    assert ended.end_reason == "max_utterance_duration"
    assert sm.state == SpeechState.SILENCE
