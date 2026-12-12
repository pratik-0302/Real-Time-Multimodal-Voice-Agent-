"""Phase 4.3.8 regression tests: session cap, strict config validation, WS security, and isolation."""

import struct
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.config import InferenceConfig, ProviderConfigError
from app.inference.text_llm import OpenAICompatibleTextLLMProvider, TextLLMValidationError
import app.main as main_mod
from app.session import SessionCapacityError, SessionManager


def test_config_strict_bool_and_http_url_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("ASR_PROVIDER", "mock")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TEXT_LLM_BASE_URL", "file:///etc/passwd")
    with pytest.raises(ProviderConfigError, match="http:// or https://"):
        InferenceConfig.from_env()

    with pytest.raises(TextLLMValidationError, match="http:// or https://"):
        OpenAICompatibleTextLLMProvider(base_url="ftp://example.com/v1")

    monkeypatch.setenv("TEXT_LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("PREWARM_ASR", "maybe")
    with pytest.raises(ProviderConfigError, match="Invalid boolean value for PREWARM_ASR"):
        InferenceConfig.from_env()


def test_session_manager_capacity_and_api_429(monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = SessionManager(max_sessions=2)
    s1 = mgr.create_session()
    s2 = mgr.create_session()
    with pytest.raises(SessionCapacityError, match="Maximum active sessions"):
        mgr.create_session()
    assert mgr.delete_session(s1.session_id) is True
    s3 = mgr.create_session()
    assert mgr.active_count == 2
    mgr.delete_session(s2.session_id)
    mgr.delete_session(s3.session_id)

    # API endpoint returns 429 when session_manager is at capacity
    monkeypatch.setenv("PIPELINE_MODE", "multimodal")
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("PREWARM_ASR", "false")
    monkeypatch.setenv("PREWARM_TTS", "false")
    small_mgr = SessionManager(max_sessions=1)
    monkeypatch.setattr(main_mod, "session_manager", small_mgr)
    with TestClient(main_mod.app) as client:
        r1 = client.post("/api/session")
        assert r1.status_code == 201
        r2 = client.post("/api/session")
        assert r2.status_code == 429
        sid = r1.json()["session_id"]
        assert client.delete(f"/api/session/{sid}").status_code == 200


def test_ws_auth_origin_malformed_and_oversized_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIPELINE_MODE", "multimodal")
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("PREWARM_ASR", "false")
    monkeypatch.setenv("PREWARM_TTS", "false")
    monkeypatch.setenv("API_AUTH_TOKEN", "test-secret-token")
    monkeypatch.setenv("ALLOWED_WS_ORIGINS", "http://127.0.0.1:5173")

    with TestClient(main_mod.app) as client:
        # 1. Unauthorized REST request rejected
        assert client.post("/api/session").status_code == 401
        r_ok = client.post("/api/session", headers={"Authorization": "Bearer test-secret-token"})
        assert r_ok.status_code == 201
        sid = r_ok.json()["session_id"]

        # 2. Invalid Origin rejected on WS
        with pytest.raises(WebSocketDisconnect) as exc_origin:
            with client.websocket_connect(
                f"/ws/audio/{sid}?token=test-secret-token",
                headers={"Origin": "https://evil.example.com"},
            ):
                pass
        assert exc_origin.value.code == 4403

        # 3. Missing/invalid token rejected on WS
        with pytest.raises(WebSocketDisconnect) as exc_auth:
            with client.websocket_connect(
                f"/ws/video/{sid}",
                headers={"Origin": "http://127.0.0.1:5173"},
            ):
                pass
        assert exc_auth.value.code == 4401

        # 4. Malformed JSON + oversized audio/video packets handled safely without crashing session
        with client.websocket_connect(
            f"/ws/audio/{sid}?token=test-secret-token",
            headers={"Origin": "http://127.0.0.1:5173"},
        ) as aws:
            aws.send_text("{not-valid-json")
            err1 = aws.receive_json()
            assert err1["type"] == "session_error"

            # Oversized audio packet (> 64 KiB)
            oversized_audio = struct.pack(">IQI", 0, 100_000, 70000) + (b"\x00" * 70000)
            aws.send_bytes(oversized_audio)
            err2 = aws.receive_json()
            assert err2["type"] == "session_error"

        with client.websocket_connect(
            f"/ws/video/{sid}?token=test-secret-token",
            headers={"Origin": "http://127.0.0.1:5173"},
        ) as vws:
            # Oversized video frame (> 2 MiB)
            oversized_video = struct.pack(">IQHHBBI", 0, 100_000, 320, 240, 1, 0, 2 * 1024 * 1024 + 10) + b"\xff\xd8"
            vws.send_bytes(oversized_video)
            err3 = vws.receive_json()
            assert err3["type"] == "session_error"

        assert client.delete(
            f"/api/session/{sid}", headers={"Authorization": "Bearer test-secret-token"}
        ).status_code == 200
