"""Phase 4.2.1 reproducible end-to-end latency baseline benchmark (Scenarios A-E)."""

from io import BytesIO
import json
import os
from pathlib import Path
import platform
import statistics
import struct
import sys
import time
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / ".env", override=False)

from app.inference.audio_framing import parse_tts_audio_frame
from app.inference.config import InferenceConfig, InferenceLimitsConfig, TTSConfig, VLMConfig
from app.inference.tts import GeminiTTSProvider, PiperTTSProvider, clear_piper_voice_cache
from app.inference.vlm import GeminiVLMProvider, MockVLMProvider
import app.main as main_mod

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase4_2_1_latency_results.json"


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 240), color=rgb).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _make_audio_pkt(seq: int, ts_us: int, amp: int) -> bytes:
    sample = struct.pack("<h", amp) * 512
    return struct.pack(">IQII", seq, ts_us, len(sample), 0)[:16] + sample


def _make_video_pkt(seq: int, ts_us: int, jpeg_bytes: bytes) -> bytes:
    return struct.pack(">IQHHBBI", seq, ts_us, 320, 240, 1, 0, len(jpeg_bytes)) + jpeg_bytes


def _summarize_ms(values: list[float]) -> dict[str, object]:
    if not values:
        return {"count": 0, "median_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    ordered = sorted(values)
    n = len(ordered)
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    p99_idx = min(n - 1, int(0.99 * (n - 1)))
    return {
        "count": n,
        "median_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
        "p99_ms": round(ordered[p99_idx], 2),
        "max_ms": round(ordered[-1], 2),
    }


def _run_scenario(
    name: str,
    vlm_mode: str,
    tts_mode: str,
    num_turns: int,
    num_frames: int,
    gemini_key: str,
    gemini_model: str,
    gemini_tts_model: str,
    clear_piper_cache: bool = False,
) -> dict[str, object]:
    if clear_piper_cache:
        clear_piper_voice_cache()
    orig_builder = main_mod._build_inference_providers

    def _builder():
        vlm_cfg = VLMConfig(provider=vlm_mode, gemini_api_key=gemini_key, gemini_model=gemini_model)  # type: ignore[arg-type]
        tts_cfg = TTSConfig(
            provider=tts_mode,  # type: ignore[arg-type]
            gemini_api_key=gemini_key,
            gemini_tts_model=gemini_tts_model,
            piper_model_path=str(PIPER_MODEL),
            piper_chunk_bytes=8192,
        )
        limits = InferenceLimitsConfig()
        vlm = GeminiVLMProvider(vlm_cfg, limits=limits) if vlm_mode == "gemini" else MockVLMProvider(limits=limits)
        if tts_mode == "piper":
            tts = PiperTTSProvider(tts_cfg, limits=limits)
        elif tts_mode == "gemini":
            tts = GeminiTTSProvider(tts_cfg, limits=limits)
        else:
            raise ValueError(tts_mode)
        return vlm, tts, InferenceConfig(vlm=vlm_cfg, tts=tts_cfg, limits=limits)

    main_mod._build_inference_providers = _builder
    turns_out: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    colors = [(220, 40, 40), (40, 220, 40), (40, 40, 220), (220, 220, 40)]

    try:
        with TestClient(main_mod.app) as client:
            sid = client.post("/api/session").json()["session_id"]
            if num_frames > 0:
                with client.websocket_connect(f"/ws/video/{sid}") as vws:
                    for fi in range(num_frames):
                        vws.send_bytes(
                            _make_video_pkt(fi, 900_000 + fi * 100_000, _make_jpeg(colors[fi % len(colors)]))
                        )
                    time.sleep(0.08)

            with client.websocket_connect(f"/ws/audio/{sid}?inference=1") as aws:
                ts = 1_500_000
                seq = 0
                for t_idx in range(num_turns):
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
                    saw_done = False
                    saw_final = False
                    err_info = None
                    chunks = 0
                    while not (saw_done and saw_final):
                        msg = aws.receive()
                        if "text" in msg and msg["text"]:
                            ev = json.loads(msg["text"])
                            etype = ev.get("type")
                            if etype == "tts_completed":
                                saw_done = True
                            elif etype == "inference_error":
                                err_info = {"stage": ev.get("stage"), "error": ev.get("error")}
                                saw_done = True
                                saw_final = True
                        elif "bytes" in msg and msg["bytes"]:
                            bf = parse_tts_audio_frame(msg["bytes"])
                            if bf.is_final:
                                saw_final = True
                            else:
                                if first_audio_ns is None:
                                    first_audio_ns = time.perf_counter_ns()
                                chunks += 1

                    if err_info is not None:
                        failures.append({"turn": t_idx + 1, "cold": t_idx == 0 and clear_piper_cache, **err_info})
                    else:
                        turns_out.append(
                            {
                                "turn": t_idx + 1,
                                "cold": t_idx == 0 and clear_piper_cache,
                                "client_ttfab_ms": round((first_audio_ns - t_last_voice_ns) / 1e6, 2)
                                if first_audio_ns
                                else None,
                                "chunks": chunks,
                            }
                        )

            status = client.get(f"/api/session/{sid}").json()
            assert client.delete(f"/api/session/{sid}").status_code == 200
    finally:
        main_mod._build_inference_providers = orig_builder

    warm_ttfab = [t["client_ttfab_ms"] for t in turns_out if not t["cold"] and t["client_ttfab_ms"] is not None]
    all_ttfab = [t["client_ttfab_ms"] for t in turns_out if t["client_ttfab_ms"] is not None]
    m = status["metrics"]
    return {
        "scenario": name,
        "vlm_provider": vlm_mode,
        "tts_provider": tts_mode,
        "num_frames": num_frames,
        "turns": turns_out,
        "failures": failures,
        "all_ttfab": _summarize_ms(all_ttfab),
        "warm_ttfab": _summarize_ms(warm_ttfab),
        "stage_metrics": {
            "vad_inference": m["vad_inference"],
            "utterance_dispatch_wait": m["utterance_dispatch_wait"],
            "video_selection": m["video_selection"],
            "vlm_ttft": m["vlm_ttft"],
            "vlm_first_sentence": m["vlm_first_sentence"],
            "tts_synthesis_ttfb": m["tts_synthesis_ttfb"],
            "pipeline_first_audio_enqueue": m["pipeline_first_audio_enqueue"],
            "audio_ws_queue_wait": m["audio_ws_queue_wait"],
            "ws_binary_send": m["ws_binary_send"],
        },
    }


def main() -> None:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    gemini_tts_model = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts").strip()

    scenarios: list[dict[str, object]] = []
    # A. Mock VLM + Piper TTS (cold + 5 warm)
    scenarios.append(
        _run_scenario(
            "A_mock_vlm_piper_tts",
            "mock",
            "piper",
            num_turns=6,
            num_frames=1,
            gemini_key=gemini_key,
            gemini_model=gemini_model,
            gemini_tts_model=gemini_tts_model,
            clear_piper_cache=True,
        )
    )

    if gemini_key:
        # B. Live Gemini VLM + Piper TTS (1 frame, 4 turns)
        scenarios.append(
            _run_scenario(
                "B_live_gemini_vlm_piper_tts",
                "gemini",
                "piper",
                num_turns=4,
                num_frames=1,
                gemini_key=gemini_key,
                gemini_model=gemini_model,
                gemini_tts_model=gemini_tts_model,
            )
        )
        # C. Live Gemini VLM + Gemini TTS (2 turns to probe hosted TTS / quota)
        scenarios.append(
            _run_scenario(
                "C_live_gemini_vlm_gemini_tts",
                "gemini",
                "gemini",
                num_turns=2,
                num_frames=1,
                gemini_key=gemini_key,
                gemini_model=gemini_model,
                gemini_tts_model=gemini_tts_model,
            )
        )
        # D. Live Gemini VLM + Piper TTS (0 frames, 3 turns)
        scenarios.append(
            _run_scenario(
                "D_live_gemini_vlm_0_frames",
                "gemini",
                "piper",
                num_turns=3,
                num_frames=0,
                gemini_key=gemini_key,
                gemini_model=gemini_model,
                gemini_tts_model=gemini_tts_model,
            )
        )
        # E. Live Gemini VLM + Piper TTS (2 and 4 frames, 2 turns each)
        for nf in (2, 4):
            scenarios.append(
                _run_scenario(
                    f"E_live_gemini_vlm_{nf}_frames",
                    "gemini",
                    "piper",
                    num_turns=2,
                    num_frames=nf,
                    gemini_key=gemini_key,
                    gemini_model=gemini_model,
                    gemini_tts_model=gemini_tts_model,
                )
            )

    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "gemini_model": gemini_model,
        "gemini_tts_model": gemini_tts_model,
        "piper_model": PIPER_MODEL.name,
        "has_gemini_api_key": bool(gemini_key),
        "scenarios": scenarios,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
