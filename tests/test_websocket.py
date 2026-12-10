"""Integration tests for FastAPI session endpoints and /ws/audio WebSocket."""

import struct
import sys
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.packet_parser import EXPECTED_SAMPLES
from app.main import app
from app.session import SessionManager
import pytest
from starlette.websockets import WebSocketDisconnect


def _make_audio_packet(seq: int, timestamp_us: int, amplitude: int) -> bytes:
    samples = np.full(EXPECTED_SAMPLES, amplitude, dtype=np.int16)
    pcm = samples.astype("<i2").tobytes()
    header = struct.pack(">IQI", seq, timestamp_us, len(pcm))
    return header + pcm


def test_session_lifecycle_and_metrics() -> None:
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    created = client.post("/api/session")
    assert created.status_code == 201
    session_id = created.json()["session_id"]

    status = client.get(f"/api/session/{session_id}")
    assert status.status_code == 200
    assert status.json()["session_id"] == session_id

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert session_id in metrics.json()["sessions"]

    deleted = client.delete(f"/api/session/{session_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/session/{session_id}").status_code == 404


def test_audio_websocket_speech_and_barge_in_flow() -> None:
    client = TestClient(app)
    session_id = client.post("/api/session").json()["session_id"]

    try:
        with client.websocket_connect(f"/ws/audio/{session_id}") as ws:
            # Send 3 voiced frames -> expect speech_start
            for seq in range(3):
                ws.send_bytes(_make_audio_packet(seq, (seq + 1) * 32_000, amplitude=4000))
            ev_start = ws.receive_json()
            assert ev_start["type"] == "speech_start"
            assert ev_start["session_id"] == session_id

            # Send 4 silent frames -> expect speech_end (128 ms hangover)
            for seq in range(3, 7):
                ws.send_bytes(_make_audio_packet(seq, (seq + 1) * 32_000, amplitude=0))
            ev_end = ws.receive_json()
            assert ev_end["type"] == "speech_end"
            assert ev_end["reason"] == "hangover_complete"

            # Simulate AI playback active, then 2 voiced frames -> expect barge_in + stop_playback
            ws.send_json(
                {
                    "type": "playback_started",
                    "session_id": session_id,
                    "turn_id": "turn_007",
                }
            )
            ws.send_bytes(_make_audio_packet(7, 8 * 32_000, amplitude=4000))
            ws.send_bytes(_make_audio_packet(8, 9 * 32_000, amplitude=4000))

            events = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            types = [e["type"] for e in events]
            assert types == ["speech_start", "barge_in", "stop_playback"]
            assert events[1]["turn_id"] == "turn_007"
            assert events[2]["turn_id"] == "turn_007"

        status = client.get(f"/api/session/{session_id}").json()
        assert status["completed_utterances"] >= 1
    finally:
        client.delete(f"/api/session/{session_id}")


def test_single_audio_websocket_per_session_and_silero_mode_validation() -> None:
    client = TestClient(app)
    session_id = client.post("/api/session").json()["session_id"]

    try:
        with client.websocket_connect(f"/ws/audio/{session_id}"):
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect(f"/ws/audio/{session_id}"):
                    pass
            assert exc_info.value.code == 4009
    finally:
        client.delete(f"/api/session/{session_id}")

    mgr = SessionManager(silero_model_path=None, vad_mode="silero")
    with pytest.raises(RuntimeError, match="SILERO_VAD_ONNX_PATH"):
        mgr.create_session()
