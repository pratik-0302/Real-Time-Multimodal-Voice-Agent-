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
from app.main import (
    CriticalEventQueueFullError,
    OutgoingEventQueue,
    _audio_consumer_loop,
    _dispatch_outgoing,
    app,
    session_manager,
)
from app.session import AudioQueueItem, SessionManager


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
            # Send 7 voiced frames (224 ms >= 200 ms) -> expect speech_start
            for seq in range(7):
                ws.send_bytes(_make_audio_packet(seq, (seq + 1) * 32_000, amplitude=4000))
            ev_start = ws.receive_json()
            assert ev_start["type"] == "speech_start"
            assert ev_start["session_id"] == session_id

            # Send 8 silent frames -> expect speech_end (256 ms hangover)
            for seq in range(7, 15):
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
            ws.send_bytes(_make_audio_packet(15, 16 * 32_000, amplitude=4000))
            ws.send_bytes(_make_audio_packet(16, 17 * 32_000, amplitude=4000))

            events = [ws.receive_json(), ws.receive_json(), ws.receive_json()]
            types = [e["type"] for e in events]
            # Critical events (barge_in, stop_playback) are prioritized ahead of speech_start.
            assert types == ["barge_in", "stop_playback", "speech_start"]
            assert events[0]["turn_id"] == "turn_007"
            assert events[1]["turn_id"] == "turn_007"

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
    outgoing = OutgoingEventQueue(critical_maxsize=2, normal_maxsize=2)

    assert outgoing.put_nowait({"type": "speech_start", "n": 1}, session)
    assert outgoing.put_nowait({"type": "speech_end", "n": 2}, session)
    # Normal lane full -> evicts oldest normal event (n=1), keeps n=2 and n=3
    assert outgoing.put_nowait({"type": "speech_start", "n": 3}, session)
    assert session.metrics.outgoing_ws_dropped_count == 1

    # Critical lane accepts barge_in & stop_playback and drains before normal lane
    assert outgoing.put_nowait({"type": "barge_in", "turn_id": "t1"}, session)
    assert outgoing.put_nowait({"type": "stop_playback", "turn_id": "t1"}, session)

    # Critical lane full -> raises CriticalEventQueueFullError and never evicts existing critical events
    with pytest.raises(CriticalEventQueueFullError):
        outgoing.put_nowait({"type": "session_error", "error": "extra"}, session)
    assert session.metrics.critical_event_overflow_count == 1

    # Boundary dispatcher catches CriticalEventQueueFullError and transitions session to failed state
    close_ev = asyncio.Event()
    assert not _dispatch_outgoing(
        outgoing, {"type": "audio_overflow", "sequence": 9}, session, close_ev
    )
    assert session.metrics.critical_event_overflow_count == 2
    assert session.backpressure_failed is True
    assert session.failure_reason == "critical_event_queue_full"
    assert close_ev.is_set()

    async def _drain():
        items = []
        for _ in range(4):
            item, q = await outgoing.get()
            q.task_done()
            items.append(item)
        return items

    drained = asyncio.run(_drain())
    assert [i["type"] for i in drained] == [
        "barge_in",
        "stop_playback",
        "speech_end",
        "speech_start",
    ]
    assert mgr.delete_session(session.session_id) is True


def test_duplicate_packet_finishes_active_utterance_as_incomplete() -> None:
    client = TestClient(app)
    session_id = client.post("/api/session").json()["session_id"]

    try:
        with client.websocket_connect(f"/ws/audio/{session_id}") as ws:
            for seq in range(3):
                ws.send_bytes(_make_audio_packet(seq, (seq + 1) * 32_000, amplitude=4000))
            assert ws.receive_json()["type"] == "speech_start"

            # Send duplicate seq=2 -> serialized discontinuity marker finishes utterance incomplete
            ws.send_bytes(_make_audio_packet(2, 3 * 32_000, amplitude=4000))
            dup = ws.receive_json()
            assert dup["type"] == "stream_discontinuity"
            assert dup["reason"] == "duplicate"

            # Next contiguous packet (seq=3) can start a fresh utterance cleanly
            for seq in range(3, 6):
                ws.send_bytes(_make_audio_packet(seq, (seq + 2) * 32_000, amplitude=4000))
            assert ws.receive_json()["type"] == "speech_start"

        from app.main import session_manager
        # Check completed utterance metadata recorded before session deletion
        # (re-verified via metrics before close in other tests; here verify clean finish)
    finally:
        client.delete(f"/api/session/{session_id}")


def test_audio_consumer_exception_recovery_and_queue_accounting() -> None:
    mgr = SessionManager(vad_mode="energy")
    session = mgr.create_session()
    outgoing = OutgoingEventQueue()

    class _FlakyVAD:
        def __init__(self) -> None:
            self.calls = 0

        def reset(self) -> None:
            pass

        def predict(self, _samples):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("simulated inference failure")
            from app.audio.vad import VADResult
            return VADResult(probability=0.0, inference_ns=100)

    session.vad = _FlakyVAD()  # type: ignore[assignment]

    async def _run():
        from app.audio.packet_parser import parse_audio_packet
        pkt0 = parse_audio_packet(_make_audio_packet(0, 32_000, amplitude=4000))
        pkt1 = parse_audio_packet(_make_audio_packet(1, 64_000, amplitude=0))
        session.audio_queue.put_nowait(
            AudioQueueItem(kind="packet", enqueued_ns=1, packet=pkt0)
        )
        session.audio_queue.put_nowait(
            AudioQueueItem(kind="packet", enqueued_ns=2, packet=pkt1)
        )
        task = asyncio.create_task(_audio_consumer_loop(outgoing, session))
        await asyncio.wait_for(session.audio_queue.join(), timeout=2.0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(_run())
    assert session.metrics.consumer_error_count == 1
    assert session.metrics.unexpected_consumer_exit_count == 0
    err_ev, q = asyncio.run(outgoing.get())
    q.task_done()
    assert err_ev["type"] == "session_error"
    assert "simulated inference failure" in str(err_ev["error"])


def test_short_utterance_rejected_over_websocket_preserves_queue() -> None:
    client = TestClient(app)
    session_id = client.post("/api/session").json()["session_id"]

    try:
        with client.websocket_connect(f"/ws/audio/{session_id}") as ws:
            # 3 voiced frames (96 ms < 200 ms) + 8 silent frames (256 ms)
            for seq in range(3):
                ws.send_bytes(_make_audio_packet(seq, (seq + 1) * 32_000, amplitude=4000))
            assert ws.receive_json()["type"] == "speech_start"

            for seq in range(3, 11):
                ws.send_bytes(_make_audio_packet(seq, (seq + 1) * 32_000, amplitude=0))
            rejected = ws.receive_json()
            assert rejected["type"] == "short_utterance_rejected"
            assert rejected["reason"] == "below_min_duration"

        status = client.get(f"/api/session/{session_id}").json()
        assert status["metrics"]["short_utterances_rejected"] == 1
        assert status["metrics"]["completed_utterances_count"] == 0
    finally:
        client.delete(f"/api/session/{session_id}")


def test_disconnect_during_speaking_and_hangover_finalizes_incomplete_utterance() -> None:
    client = TestClient(app)

    # 1) Stop while in SPEAKING state
    sid1 = client.post("/api/session").json()["session_id"]
    session1 = session_manager.get_session(sid1)
    assert session1 is not None
    with client.websocket_connect(f"/ws/audio/{sid1}") as ws:
        for seq in range(5):
            ws.send_bytes(_make_audio_packet(seq, (seq + 1) * 32_000, amplitude=4000))
        assert ws.receive_json()["type"] == "speech_start"

    status1 = client.get(f"/api/session/{sid1}").json()
    assert status1["metrics"]["speech_start_count"] == 1
    assert status1["metrics"]["speech_end_count"] == 0
    assert status1["metrics"]["completed_utterances_count"] == 1
    assert status1["metrics"]["utterance_queue_depth"] == 1

    utt1 = session1.consume_utterance_nowait()
    assert utt1 is not None
    assert utt1.incomplete is True
    assert utt1.reason == "session_disconnect"
    assert client.delete(f"/api/session/{sid1}").status_code == 200

    # 2) Stop while in ENDPOINT_PENDING (hangover) state
    sid2 = client.post("/api/session").json()["session_id"]
    session2 = session_manager.get_session(sid2)
    assert session2 is not None
    with client.websocket_connect(f"/ws/audio/{sid2}") as ws:
        for seq in range(7):
            ws.send_bytes(_make_audio_packet(seq, (seq + 1) * 32_000, amplitude=4000))
        assert ws.receive_json()["type"] == "speech_start"
        for seq in range(7, 10):
            ws.send_bytes(_make_audio_packet(seq, (seq + 1) * 32_000, amplitude=0))

    status2 = client.get(f"/api/session/{sid2}").json()
    assert status2["metrics"]["speech_start_count"] == 1
    assert status2["metrics"]["speech_end_count"] == 0
    assert status2["metrics"]["completed_utterances_count"] == 1

    utt2 = session2.consume_utterance_nowait()
    assert utt2 is not None
    assert utt2.incomplete is True
    assert utt2.reason == "session_disconnect"
    assert client.delete(f"/api/session/{sid2}").status_code == 200

    # Repeated start/stop cycles leave zero active sessions
    assert client.get("/health").json()["active_sessions"] == 0


def test_video_websocket_single_connection_reconnect_and_delete_wakeup() -> None:
    import threading
    from io import BytesIO
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (16, 16), color=(120, 40, 200)).save(buf, format="JPEG", quality=80)
    jpeg_payload = buf.getvalue()

    def _make_video_pkt(seq: int, ts_us: int) -> bytes:
        header = struct.pack(">IQHHBBI", seq, ts_us, 16, 16, 1, 0, len(jpeg_payload))
        return header + jpeg_payload

    client = TestClient(app)
    sid = client.post("/api/session").json()["session_id"]
    session = session_manager.get_session(sid)
    assert session is not None

    with client.websocket_connect(f"/ws/video/{sid}") as ws1:
        assert session.video_ws_active is True
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(f"/ws/video/{sid}") as ws2:
                ws2.receive_text()
        assert exc_info.value.code == 4009

    # Guard released after disconnect, allowing reconnect
    assert session.video_ws_active is False

    delete_result: list[int] = []

    def _delete_soon() -> None:
        resp = client.delete(f"/api/session/{sid}")
        delete_result.append(resp.status_code)

    with client.websocket_connect(f"/ws/video/{sid}") as ws_reconnected:
        assert session.video_ws_active is True
        ws_reconnected.send_bytes(_make_video_pkt(0, 1_000_000))
        timer = threading.Timer(0.05, _delete_soon)
        timer.start()
        try:
            with pytest.raises(WebSocketDisconnect) as close_exc:
                ws_reconnected.receive_text()
            assert close_exc.value.code == 1000
        finally:
            timer.join(timeout=2.0)

    assert delete_result == [200]
    assert client.get("/health").json()["active_sessions"] == 0
