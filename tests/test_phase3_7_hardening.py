"""Phase 3.7 regression tests: optional auth/origin/metrics redaction, Silero session reuse, and VideoFrameBuffer metrics."""

from io import BytesIO
from pathlib import Path
import sys
from fastapi.testclient import TestClient
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.main import app
from app.session import SessionManager
from app.video.frame_buffer import VideoFrame, VideoFrameBuffer, VisualBufferConfig


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_optional_api_auth_origin_and_metrics_redaction(monkeypatch) -> None:
    monkeypatch.setenv("API_AUTH_TOKEN", "secret-test-token")
    monkeypatch.setenv("ALLOWED_WS_ORIGINS", "http://127.0.0.1:5173")
    monkeypatch.setenv("EXPOSE_METRICS_SESSION_IDS", "false")

    with TestClient(app) as client:
        # Unauthenticated REST rejected
        assert client.post("/api/session").status_code == 401
        assert client.get("/metrics").status_code == 401
        # Health remains unauthenticated
        assert client.get("/health").status_code == 200

        headers = {"Authorization": "Bearer secret-test-token"}
        created = client.post("/api/session", headers=headers)
        assert created.status_code == 201
        sid = created.json()["session_id"]

        # Metrics redacts session IDs when EXPOSE_METRICS_SESSION_IDS=false
        m = client.get("/metrics", headers=headers).json()
        assert m["active_sessions"] >= 1
        assert "sessions" not in m

        # Disallowed WebSocket Origin rejected before accept
        with pytest.raises(Exception):
            with client.websocket_connect(
                f"/ws/audio/{sid}?token=secret-test-token",
                headers={"origin": "https://evil.example"},
            ):
                pass

        # Missing WebSocket token rejected before accept
        with pytest.raises(Exception):
            with client.websocket_connect(
                f"/ws/audio/{sid}",
                headers={"origin": "http://127.0.0.1:5173"},
            ):
                pass

        # Authorized WebSocket with allowed Origin succeeds
        with client.websocket_connect(
            f"/ws/audio/{sid}?token=secret-test-token",
            headers={"origin": "http://127.0.0.1:5173"},
        ):
            pass

        assert client.delete(f"/api/session/{sid}", headers=headers).status_code == 200


def test_silero_session_manager_shares_ort_session(monkeypatch) -> None:
    created_sessions: list[object] = []

    class _FakeSileroVAD:
        def __init__(self, model_path, session=None) -> None:
            if session is None:
                self._session = object()
                created_sessions.append(self._session)
            else:
                self._session = session

        def reset(self) -> None:
            return None

    monkeypatch.setattr("app.session.SileroOnnxVAD", _FakeSileroVAD)
    fake_model = Path(__file__).resolve()  # exists() == True
    mgr = SessionManager(silero_model_path=fake_model, vad_mode="silero")
    s1 = mgr.create_session()
    s2 = mgr.create_session()
    assert len(created_sessions) == 1
    assert s1.vad._session is s2.vad._session
    mgr.delete_session(s1.session_id)
    mgr.delete_session(s2.session_id)


def test_video_buffer_corrupt_frame_preserves_retained_and_no_double_count() -> None:
    buf = VideoFrameBuffer(
        config=VisualBufferConfig(
            capacity=1,
            max_age_us=1_000_000,
            max_buffer_bytes=5000,
            max_idle_heartbeat_us=0,
        )
    )
    j1 = _make_jpeg((10, 20, 30))
    buf.push(VideoFrame(sequence=0, timestamp_us=1_000_000, payload=j1, width=64, height=64, encoding="jpeg"))
    assert len(buf) == 1

    # Corrupted frame way past max_age_us must NOT evict valid retained frame
    buf.push(VideoFrame(sequence=1, timestamp_us=10_000_000, payload=b"not-a-jpeg", width=64, height=64, encoding="jpeg"))
    assert len(buf) == 1
    assert buf.last_outcome.stale_evicted == 0
    assert buf.last_outcome.invalid_rejected == 1

    # Frame exceeding both capacity (1) and max_buffer_bytes counts 1 eviction, not 2
    buf2 = VideoFrameBuffer(
        config=VisualBufferConfig(
            capacity=1,
            max_age_us=5_000_000,
            max_buffer_bytes=len(j1) + 10,
            max_idle_heartbeat_us=0,
        )
    )
    buf2.push(VideoFrame(sequence=0, timestamp_us=1_000_000, payload=j1, width=64, height=64, encoding="jpeg"))
    j2 = _make_jpeg((200, 100, 50))
    buf2.push(VideoFrame(sequence=1, timestamp_us=2_000_000, payload=j2, width=64, height=64, encoding="jpeg"))
    assert (buf2.last_outcome.capacity_evicted + buf2.last_outcome.memory_cap_evicted) == 1
    assert buf2.dropped_count == 1
