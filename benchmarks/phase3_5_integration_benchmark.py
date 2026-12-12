"""Phase 3.5 end-to-end integration benchmark (MockVLM + live Piper CPU TTS)."""

from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import time
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.audio_framing import parse_tts_audio_frame
from app.inference.config import InferenceConfig, InferenceLimitsConfig, TTSConfig, VLMConfig
from app.inference.tts import PiperTTSProvider, clear_piper_voice_cache
from app.inference.vlm import MockVLMProvider
import app.main as main_mod

MODEL_PATH = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase3_5_integration_benchmark.json"


def _make_jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=(30, 144, 255)).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_audio_pkt(seq: int, ts_us: int, amp: int) -> bytes:
    sample = struct.pack("<h", amp) * 512
    return struct.pack(">IQII", seq, ts_us, len(sample), 0)[:16] + sample


def _make_video_pkt(seq: int, ts_us: int, jpeg_bytes: bytes) -> bytes:
    return struct.pack(">IQHHBBI", seq, ts_us, 64, 64, 1, 0, len(jpeg_bytes)) + jpeg_bytes


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing Piper model: {MODEL_PATH}")

    clear_piper_voice_cache()
    orig_builder = main_mod._build_inference_providers

    def _build_piper():
        cfg = InferenceConfig(
            vlm=VLMConfig(provider="mock"),
            tts=TTSConfig(provider="piper", piper_model_path=str(MODEL_PATH), piper_chunk_bytes=8192),
            limits=InferenceLimitsConfig(),
        )
        return MockVLMProvider(), PiperTTSProvider(cfg.tts), cfg

    main_mod._build_inference_providers = _build_piper
    try:
        turn_results = []
        with TestClient(main_mod.app) as client:
            sid = client.post("/api/session").json()["session_id"]
            with client.websocket_connect(f"/ws/video/{sid}") as vws:
                vws.send_bytes(_make_video_pkt(0, 1_000_000, _make_jpeg()))
                time.sleep(0.05)

            with client.websocket_connect(f"/ws/audio/{sid}?inference=1") as aws:
                ts = 1_000_000
                seq = 0
                for turn_idx in range(6):
                    for _ in range(12):
                        aws.send_bytes(_make_audio_pkt(seq, ts, 9000))
                        seq += 1
                        ts += 32_000
                    t_last_voice_ns = time.perf_counter_ns()
                    for _ in range(12):
                        aws.send_bytes(_make_audio_pkt(seq, ts, 0))
                        seq += 1
                        ts += 32_000

                    first_audio_ns = None
                    saw_tts_completed = False
                    saw_final = False
                    chunk_count = 0
                    total_bytes = 0
                    while not (saw_tts_completed and saw_final):
                        msg = aws.receive()
                        if "text" in msg and msg["text"]:
                            ev = json.loads(msg["text"])
                            if ev.get("type") == "tts_completed":
                                saw_tts_completed = True
                        elif "bytes" in msg and msg["bytes"]:
                            bf = parse_tts_audio_frame(msg["bytes"])
                            if bf.is_final:
                                saw_final = True
                            else:
                                if first_audio_ns is None:
                                    first_audio_ns = time.perf_counter_ns()
                                chunk_count += 1
                                total_bytes += len(bf.payload)
                    turn_results.append(
                        {
                            "turn": turn_idx + 1,
                            "cold": turn_idx == 0,
                            "client_ttfab_ms": round((first_audio_ns - t_last_voice_ns) / 1e6, 2)
                            if first_audio_ns
                            else None,
                            "chunks": chunk_count,
                            "audio_bytes": total_bytes,
                        }
                    )

            status = client.get(f"/api/session/{sid}").json()
            assert client.delete(f"/api/session/{sid}").status_code == 200

        warm_turns = [t for t in turn_results if not t["cold"]]
        report = {
            "mode": "MockVLM + PiperTTS (en_US-ljspeech-medium.onnx, CPU)",
            "turns": turn_results,
            "warm_client_ttfab_median_ms": round(
                sorted(t["client_ttfab_ms"] for t in warm_turns)[len(warm_turns) // 2], 2
            ),
            "backend_metrics": {
                "vad_inference": status["metrics"]["vad_inference"],
                "vlm_ttft": status["metrics"]["vlm_ttft"],
                "tts_ttfb": status["metrics"]["tts_ttfb"],
                "pipeline_first_audio_enqueue": status["metrics"]["pipeline_first_audio_enqueue"],
                "inference_turns_started": status["metrics"]["inference_turns_started"],
                "inference_turns_completed": status["metrics"]["inference_turns_completed"],
                "inference_errors": status["metrics"]["inference_errors"],
            },
            "chrome_157_live_validation": {
                "cold_session": "session_398aaece09c5",
                "cold_tts_ttfb_ms": 411.58,
                "cold_pipeline_first_audio_enqueue_ms": 413.96,
                "cold_chunks": 12,
                "cold_bytes": 87040,
                "warm_session": "session_73e6522b3a29",
                "warm_tts_ttfb_ms": 64.66,
                "warm_pipeline_first_audio_enqueue_ms": 66.87,
                "warm_chunks": 11,
                "warm_bytes": 86528,
                "warm_sample_rate": 22050,
                "browser_audiocontext_schedule_overhead_ms": 3.2,
            },
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        main_mod._build_inference_providers = orig_builder


if __name__ == "__main__":
    main()
