"""Integration tests for FastAPI session endpoints and /ws/audio WebSocket."""

import asyncio
import struct
import sys
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.packet_parser import EXPECTED_SAMPLES
from app.main import app, enqueue_outgoing_event
from app.session import SessionManager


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
        assert status["metrics"]["completed_utterances_count"] >= 1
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


def test_sequence_gap_marks_utterance_incomplete_and_recovers_cleanly() -> None:
    client = TestClient(app)
    session_id = client.post("/api/session").json()["session_id"]

    try:
        with client.websocket_connect(f"/ws/audio/{session_id}") as ws:
            # Start speech (3 voiced frames)
            for seq in range(3):
                ws.send_bytes(_make_audio_packet(seq, (seq + 1) * 32_000, amplitude=4000))
            assert ws.receive_json()["type"] == "speech_start"

            # Introduce sequence gap: jump from seq 2 -> seq 5
            ws.send_bytes(_make_audio_packet(5, 6 * 32_000, amplitude=4000))
            discont = ws.receive_json()
            assert discont["type"] == "stream_discontinuity"
            assert discont["reason"] == "sequence_gap"
            assert discont["missing_count"] == 2

            # Duplicate packet is reported and ignored
            ws.send_bytes(_make_audio_packet(5, 6 * 32_000, amplitude=4000))
            dup = ws.receive_json()
            assert dup["type"] == "stream_discontinuity"
            assert dup["reason"] == "duplicate"

            status = client.get(f"/api/session/{session_id}").json()
            assert status["audio_stream_incomplete"] is True
            assert status["metrics"]["audio_sequence_gaps"] == 2
            assert status["metrics"]["audio_duplicates"] == 1
    finally:
        client.delete(f"/api/session/{session_id}")


def test_bounded_outgoing_ws_queue_preserves_critical_events() -> None:
    mgr = SessionManager(vad_mode="energy")
    session = mgr.create_session()
    outgoing: asyncio.Queue[dict[str, object]] = asyncio.Queue(maxsize=3)

    assert enqueue_outgoing_event(outgoing, {"type": "speech_start", "n": 1}, session)
    assert enqueue_outgoing_event(outgoing, {"type": "speech_end", "n": 2}, session)
    assert enqueue_outgoing_event(outgoing, {"type": "speech_start", "n": 3}, session)

    # Queue is full; non-critical event is dropped
    assert not enqueue_outgoing_event(outgoing, {"type": "speech_end", "n": 4}, session)

    # Critical barge_in evicts oldest non-critical event and is preserved
    assert enqueue_outgoing_event(outgoing, {"type": "barge_in", "turn_id": "t1"}, session)

    items = [outgoing.get_nowait() for _ in range(3)]
    assert [i["type"] for i in items] == ["speech_end", "speech_start", "barge_in"]
    assert session.metrics.outgoing_ws_dropped_count == 2
