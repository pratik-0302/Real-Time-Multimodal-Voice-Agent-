"""Unit tests for configurable frame-level VAD diagnostic logging."""

import logging
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.diagnostics import VADFrameDiagnostics, is_vad_diagnostics_enabled
from app.audio.packet_parser import AudioPacket, EXPECTED_SAMPLES, parse_audio_packet
from app.audio.state_machine import SpeechStateMachine, VADConfig
from app.audio.vad import EnergyVAD


def _make_frame(seq: int, amplitude: int) -> AudioPacket:
    pcm = np.full(EXPECTED_SAMPLES, amplitude, dtype="<i2").tobytes()
    header = struct.pack(">IQI", seq, (seq + 1) * 32_000, len(pcm))
    return parse_audio_packet(header + pcm)


def test_diagnostics_disabled_by_default_and_via_env(monkeypatch, caplog) -> None:
    monkeypatch.delenv("VAD_DIAGNOSTICS", raising=False)
    assert is_vad_diagnostics_enabled() is False

    caplog.set_level(logging.INFO, logger="app.audio.diagnostics")
    vad = EnergyVAD(scale_rms=0.05)
    sm = SpeechStateMachine(VADConfig())
    diag = VADFrameDiagnostics(sample_interval_frames=1)
    assert diag.enabled is False

    for seq in range(5):
        pkt = _make_frame(seq, amplitude=4000)
        res = vad.predict(pkt.samples_float32)
        tr = sm.process_frame(pkt, res.probability)
        assert (
            diag.maybe_log(
                session_id="session_off",
                timestamp_us=pkt.timestamp_us,
                vad_result=res,
                state_machine=sm,
                transition=tr,
            )
            is False
        )
    assert len(caplog.records) == 0

    monkeypatch.setenv("VAD_DIAGNOSTICS", "0")
    assert is_vad_diagnostics_enabled() is False


def test_diagnostics_enabled_via_env_logs_on_state_change_and_interval(
    monkeypatch, caplog
) -> None:
    monkeypatch.setenv("VAD_DIAGNOSTICS", "true")
    assert is_vad_diagnostics_enabled() is True

    caplog.set_level(logging.INFO, logger="app.audio.diagnostics")
    vad = EnergyVAD(scale_rms=0.05)
    sm = SpeechStateMachine(VADConfig())
    diag = VADFrameDiagnostics(sample_interval_frames=5)
    assert diag.enabled is True

    # Frames 0..3 silent -> only frame 4 (5th frame) hits interval; 0..3 are skipped.
    for seq in range(5):
        pkt = _make_frame(seq, amplitude=0)
        res = vad.predict(pkt.samples_float32)
        tr = sm.process_frame(pkt, res.probability)
        logged = diag.maybe_log(
            session_id="session_diag",
            timestamp_us=pkt.timestamp_us,
            vad_result=res,
            state_machine=sm,
            transition=tr,
        )
        assert logged is (seq == 4)

    # Frame 5 voiced -> phase changes SILENCE -> CONFIRMING -> logged immediately.
    pkt5 = _make_frame(5, amplitude=4000)
    res5 = vad.predict(pkt5.samples_float32)
    tr5 = sm.process_frame(pkt5, res5.probability)
    assert (
        diag.maybe_log(
            session_id="session_diag",
            timestamp_us=pkt5.timestamp_us,
            vad_result=res5,
            state_machine=sm,
            transition=tr5,
        )
        is True
    )
    assert "state=CONFIRMING" in caplog.records[-1].message

    # Frame 6 confirming, Frame 7 -> SPEAKING + speech_start.
    for seq in (6, 7):
        pkt = _make_frame(seq, amplitude=4000)
        res = vad.predict(pkt.samples_float32)
        tr = sm.process_frame(pkt, res.probability)
        diag.maybe_log(
            session_id="session_diag",
            timestamp_us=pkt.timestamp_us,
            vad_result=res,
            state_machine=sm,
            transition=tr,
        )

    last_msg = caplog.records[-1].message
    for expected_field in (
        "session_id=session_diag",
        "timestamp_us=256000",
        "rms=",
        "prob=",
        "state=SPEAKING",
        "entry_th=0.55",
        "exit_th=0.40",
        "voiced_frames=3",
        "hangover=0",
        "utt_ms=96",
        "speech_start",
    ):
        assert expected_field in last_msg
    assert "pcm_bytes" not in last_msg
    assert "samples_int16" not in last_msg
