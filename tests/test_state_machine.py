"""Unit tests for the four-state speech state machine."""

import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.packet_parser import AudioPacket, EXPECTED_SAMPLES, parse_audio_packet
from app.audio.state_machine import SpeechState, SpeechStateMachine, VADConfig


def _frame(seq: int) -> AudioPacket:
    pcm = np.zeros(EXPECTED_SAMPLES, dtype="<i2").tobytes()
    header = struct.pack(">IQI", seq, seq * 32_000, len(pcm))
    return parse_audio_packet(header + pcm)


def test_noise_spike_rejected_and_three_frames_trigger_speech_start() -> None:
    sm = SpeechStateMachine(VADConfig(normal_confirm_frames=3))

    # Single transient noise spike followed by silence should not trigger speech.
    r0 = sm.process_frame(_frame(0), 0.9)
    r1 = sm.process_frame(_frame(1), 0.1)
    assert r0.state == SpeechState.SILENCE
    assert r1.state == SpeechState.SILENCE

    # Three consecutive qualifying frames trigger SPEECH_START with pre-roll (no duplicate).
    assert sm.process_frame(_frame(2), 0.7).state == SpeechState.SILENCE
    assert sm.process_frame(_frame(3), 0.8).state == SpeechState.SILENCE
    r4 = sm.process_frame(_frame(4), 0.8)

    assert r4.state == SpeechState.SPEECH_START
    assert r4.emitted_events == ["speech_start"]
    assert [f.sequence for f in r4.forwarded_frames] == [0, 1, 2, 3, 4]
    assert sm.state == SpeechState.SPEAKING


def test_hangover_completion_and_cancellation_on_resumed_speech() -> None:
    sm = SpeechStateMachine(VADConfig(normal_confirm_frames=2, hangover_frames=4))

    sm.process_frame(_frame(0), 0.8)
    sm.process_frame(_frame(1), 0.8)
    assert sm.state == SpeechState.SPEAKING

    # 3 silent frames enter ENDPOINT_PENDING, then speech resumes -> cancels hangover.
    assert sm.process_frame(_frame(2), 0.1).state == SpeechState.ENDPOINT_PENDING
    assert sm.process_frame(_frame(3), 0.1).state == SpeechState.ENDPOINT_PENDING
    assert sm.process_frame(_frame(4), 0.1).state == SpeechState.ENDPOINT_PENDING
    resumed = sm.process_frame(_frame(5), 0.6)
    assert resumed.state == SpeechState.SPEAKING
    assert sm.state == SpeechState.SPEAKING

    # 4 consecutive frames below exit_threshold emit speech_end.
    for seq in (6, 7, 8):
        assert sm.process_frame(_frame(seq), 0.1).state == SpeechState.ENDPOINT_PENDING
    ended = sm.process_frame(_frame(9), 0.1)
    assert ended.state == SpeechState.SPEECH_END
    assert ended.emitted_events == ["speech_end"]
    assert ended.end_reason == "hangover_complete"
    assert sm.state == SpeechState.SILENCE


def test_fast_two_frame_barge_in_while_ai_playing() -> None:
    sm = SpeechStateMachine(
        VADConfig(normal_confirm_frames=3, barge_in_confirm_frames=2)
    )

    sm.process_frame(_frame(0), 0.75, is_ai_playing=True)
    res = sm.process_frame(_frame(1), 0.75, is_ai_playing=True)

    assert res.state == SpeechState.SPEECH_START
    assert res.emitted_events == ["speech_start", "barge_in"]
    assert [f.sequence for f in res.forwarded_frames] == [0, 1]


def test_max_utterance_duration_excludes_preroll_frames() -> None:
    sm = SpeechStateMachine(
        VADConfig(normal_confirm_frames=1, preroll_frames=4, max_utterance_frames=3)
    )

    # Feed 4 silent pre-roll frames first.
    for seq in range(4):
        assert sm.process_frame(_frame(seq), 0.1).state == SpeechState.SILENCE

    # 1st confirmed speech frame: 3 prior pre-roll + current (1) = 4 frames forwarded, utterance count = 1.
    start = sm.process_frame(_frame(4), 0.9)
    assert start.state == SpeechState.SPEECH_START
    assert len(start.forwarded_frames) == 4

    # 2nd speech frame stays SPEAKING (utterance count = 2 < 3).
    assert sm.process_frame(_frame(5), 0.9).state == SpeechState.SPEAKING

    # 3rd speech frame hits max_utterance_frames = 3.
    ended = sm.process_frame(_frame(6), 0.9)
    assert ended.state == SpeechState.SPEECH_END
    assert ended.end_reason == "max_utterance_duration"
    assert sm.state == SpeechState.SILENCE
