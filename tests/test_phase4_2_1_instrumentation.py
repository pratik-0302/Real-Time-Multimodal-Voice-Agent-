"""Unit tests for Phase 4.2.1 stage-level latency instrumentation."""

from pathlib import Path
import struct
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.audio_framing import parse_tts_audio_frame
from app.inference.config import InferenceConfig, InferenceLimitsConfig, TTSConfig, VLMConfig
from app.inference.tts import MockTTSProvider
from app.inference.vlm import MockVLMProvider
import app.main as main_mod


def _make_audio_pkt(seq: int, ts_us: int, amp: int) -> bytes:
    sample = struct.pack("<h", amp) * 512
    return struct.pack(">IQII", seq, ts_us, len(sample), 0)[:16] + sample


def test_stage_level_instrumentation_populates_metrics_and_redacted_traces(monkeypatch) -> None:
    def _build_mock():
        cfg = InferenceConfig(
            vlm=VLMConfig(provider="mock"),
            tts=TTSConfig(provider="mock"),
            limits=InferenceLimitsConfig(),
        )
        return MockVLMProvider(), MockTTSProvider(), cfg

    monkeypatch.setattr(main_mod, "_build_inference_providers", _build_mock)

    with TestClient(main_mod.app) as client:
        sid = client.post("/api/session").json()["session_id"]
        with client.websocket_connect(f"/ws/audio/{sid}?inference=1") as aws:
            ts = 1_000_000
            seq = 0
            for _ in range(12):
                aws.send_bytes(_make_audio_pkt(seq, ts, 9000))
                seq += 1
                ts += 32_000
            for _ in range(12):
                aws.send_bytes(_make_audio_pkt(seq, ts, 0))
                seq += 1
                ts += 32_000

            saw_tts_completed = False
            saw_final = False
            while not (saw_tts_completed and saw_final):
                msg = aws.receive()
                if "text" in msg and msg["text"]:
                    ev = __import__("json").loads(msg["text"])
                    if ev.get("type") == "tts_completed":
                        saw_tts_completed = True
                elif "bytes" in msg and msg["bytes"]:
                    bf = parse_tts_audio_frame(msg["bytes"])
                    if bf.is_final:
                        saw_final = True

        status = client.get(f"/api/session/{sid}").json()
        metrics = status["metrics"]
        for key in (
            "utterance_dispatch_wait",
            "vlm_ttft",
            "vlm_first_sentence",
            "tts_ttfb",
            "tts_synthesis_ttfb",
            "audio_ws_queue_wait",
            "ws_binary_send",
            "pipeline_first_audio_enqueue",
        ):
            assert metrics[key]["count"] >= 1, f"Missing count for {key}"

        traces = metrics["turn_stage_traces"]
        assert len(traces) == 1
        t0 = traces[0]
        assert t0["session_redacted"].endswith("...")
        assert t0["session_redacted"] != sid
        assert t0["turn_id"] == "turn_001"
        assert "vlm_ttft_ms" in t0
        assert "first_sentence_ms" in t0
        assert "tts_synth_ttfb_ms" in t0
        assert client.delete(f"/api/session/{sid}").status_code == 200
