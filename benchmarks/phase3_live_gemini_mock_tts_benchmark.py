"""Live Gemini (gemini-3.5-flash-lite) + Mock TTS Phase 3 End-to-End Validation.

Runs real multimodal Gemini SSE inference (spoken PCM16 audio + JPEG/WebP frames)
through the full FastAPI WebSocket pipeline with MockTTSProvider. Never prints secrets.
"""

import asyncio
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import wave
from dotenv import load_dotenv
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.audio_framing import parse_tts_audio_frame
from app.inference.config import InferenceConfig
from app.inference.vlm import GeminiVLMProvider, VLMImageInput, VLMRequest
from app.main import app


def _generate_spoken_pcm16(phrase: str) -> bytes:
    """Use macOS 'say' + 'afconvert' to synthesize real 16 kHz mono PCM16 speech."""
    with tempfile.TemporaryDirectory() as tmp:
        aiff_path = Path(tmp) / "speech.aiff"
        wav_path = Path(tmp) / "speech.wav"
        subprocess.run(
            ["say", "-o", str(aiff_path), phrase],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "afconvert",
                "-f",
                "WAVE",
                "-d",
                "LEI16@16000",
                "-c",
                "1",
                str(aiff_path),
                str(wav_path),
            ],
            check=True,
            capture_output=True,
        )
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            return wf.readframes(wf.getnframes())


def _make_scene_bytes(fmt: str = "JPEG", variant: int = 0) -> bytes:
    img = Image.new("RGB", (320, 240), color=(20, 40, 140) if variant == 0 else (20, 90, 40))
    draw = ImageDraw.Draw(img)
    if variant == 0:
        # Bright red rectangle on blue background
        draw.rectangle([80, 50, 240, 190], fill=(230, 30, 30))
    else:
        # Bright yellow circle on green background
        draw.ellipse([90, 50, 230, 190], fill=(245, 220, 30))
    buf = BytesIO()
    img.save(buf, format=fmt, quality=85)
    return buf.getvalue()


def _make_audio_pkt(seq: int, ts_us: int, pcm_1024: bytes) -> bytes:
    return struct.pack(">IQI", seq, ts_us, 1024) + pcm_1024


def _make_video_pkt(seq: int, ts_us: int, fmt_code: int, payload: bytes) -> bytes:
    return struct.pack(">IQHHBBI", seq, ts_us, 320, 240, fmt_code, 0, len(payload)) + payload


def _pct_summary(vals: list[float]) -> dict[str, object]:
    if not vals:
        return {"count": 0}
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    return {
        "count": int(arr.size),
        "median_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(arr[-1]), 2),
        "samples_ms": [round(float(x), 2) for x in vals],
    }


async def verify_direct_gemini_multimodal(pcm_speech: bytes, jpg_bytes: bytes, webp_bytes: bytes) -> dict[str, object]:
    cfg = InferenceConfig.from_env()
    provider = GeminiVLMProvider(cfg.vlm, limits=cfg.limits)

    req = VLMRequest(
        session_id="direct_live_test",
        turn_id="turn_001",
        request_id="req-live-direct",
        pcm_audio=pcm_speech,
        utterance_start_us=0,
        utterance_end_us=(len(pcm_speech) // 2) * 1000 // 16,
        frames=(
            VLMImageInput(payload=jpg_bytes, encoding="jpeg", timestamp_us=100_000, is_scene_change=True),
            VLMImageInput(payload=webp_bytes, encoding="webp", timestamp_us=600_000, is_scene_change=True),
        ),
        prompt_text="Answer the user's spoken question concisely based on the attached images.",
    )
    t0 = time.perf_counter_ns()
    first_tok_ns: int | None = None
    deltas: list[str] = []
    usage_dict: dict[str, object] | None = None
    finish_reason: str | None = None

    async for chunk in provider.stream_response(req):
        if chunk.delta:
            if first_tok_ns is None:
                first_tok_ns = time.perf_counter_ns()
            deltas.append(chunk.delta)
        if chunk.is_final:
            finish_reason = chunk.finish_reason
            if chunk.usage is not None:
                usage_dict = {
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "candidates_tokens": chunk.usage.candidates_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }
    total_ns = time.perf_counter_ns() - t0

    # Also verify mid-stream cancellation of live Gemini request
    cancel_ev = asyncio.Event()
    cancel_req = VLMRequest(
        session_id="direct_live_cancel",
        turn_id="turn_002",
        request_id="req-live-cancel",
        pcm_audio=pcm_speech,
        utterance_start_us=0,
        utterance_end_us=(len(pcm_speech) // 2) * 1000 // 16,
        frames=(VLMImageInput(payload=jpg_bytes, encoding="jpeg", timestamp_us=100_000),),
        cancel_event=cancel_ev,
    )
    t_c0 = time.perf_counter_ns()
    cancel_chunks = 0
    async for _ch in provider.stream_response(cancel_req):
        cancel_chunks += 1
        cancel_ev.set()
    cancel_ms = (time.perf_counter_ns() - t_c0) / 1e6

    return {
        "model": cfg.vlm.gemini_model,
        "text": "".join(deltas),
        "delta_count": len(deltas),
        "ttft_ms": round(((first_tok_ns - t0) / 1e6) if first_tok_ns else 0.0, 2),
        "total_ms": round(total_ns / 1e6, 2),
        "finish_reason": finish_reason,
        "usage": usage_dict,
        "midstream_cancel_chunks": cancel_chunks,
        "midstream_cancel_ms": round(cancel_ms, 2),
    }


def run_e2e_pipeline_turns(pcm_speech: bytes, jpg_bytes: bytes, webp_bytes: bytes, num_turns: int = 5) -> dict[str, object]:
    client = TestClient(app)
    sid = client.post("/api/session").json()["session_id"]

    # Pad PCM to 512-sample (1024-byte) frames
    rem = len(pcm_speech) % 1024
    if rem:
        pcm_speech = pcm_speech + b"\x00" * (1024 - rem)
    speech_frames = [pcm_speech[i : i + 1024] for i in range(0, len(pcm_speech), 1024)]

    client_ttfab_ms: list[float] = []
    turn_summaries: list[dict[str, object]] = []

    try:
        with client.websocket_connect(f"/ws/video/{sid}") as vws:
            vws.send_bytes(_make_video_pkt(0, 100_000, 1, jpg_bytes))
            vws.send_bytes(_make_video_pkt(1, 600_000, 2, webp_bytes))

        with client.websocket_connect(f"/ws/audio/{sid}?inference=1") as ws:
            seq = 0
            ts_us = 32_000
            for turn_idx in range(num_turns):
                last_voiced_ms: float | None = None
                for frame_bytes in speech_frames:
                    last_voiced_ms = time.perf_counter() * 1000.0
                    ws.send_bytes(_make_audio_pkt(seq, ts_us, frame_bytes))
                    seq += 1
                    ts_us += 32_000

                # 8 silent hangover frames (256 ms)
                for _ in range(8):
                    ws.send_bytes(_make_audio_pkt(seq, ts_us, b"\x00" * 1024))
                    seq += 1
                    ts_us += 32_000

                first_audio_recv_ms: float | None = None
                vlm_text = ""
                usage = None
                binary_count = 0
                saw_tts_done = False
                saw_final_bin = False
                selected_frames = 0

                while not (saw_tts_done and saw_final_bin):
                    msg = ws.receive()
                    if msg.get("text") is not None:
                        ev = json.loads(msg["text"])
                        etype = ev["type"]
                        if etype == "inference_error":
                            raise RuntimeError(f"Pipeline inference_error: {ev}")
                        if etype == "inference_started":
                            selected_frames = int(ev["selected_frames"])
                        elif etype == "vlm_completed":
                            vlm_text = str(ev["text"])
                            usage = ev.get("usage")
                        elif etype == "tts_completed":
                            saw_tts_done = True
                    elif msg.get("bytes") is not None:
                        bf = parse_tts_audio_frame(msg["bytes"])
                        if not bf.is_final and first_audio_recv_ms is None:
                            first_audio_recv_ms = time.perf_counter() * 1000.0
                        if bf.is_final:
                            saw_final_bin = True
                        else:
                            binary_count += 1

                assert last_voiced_ms is not None and first_audio_recv_ms is not None
                ttfab = first_audio_recv_ms - last_voiced_ms
                client_ttfab_ms.append(ttfab)
                turn_summaries.append(
                    {
                        "turn": turn_idx + 1,
                        "selected_frames": selected_frames,
                        "binary_audio_chunks": binary_count,
                        "vlm_text_preview": vlm_text[:160],
                        "usage": usage,
                        "client_ttfab_ms": round(ttfab, 2),
                    }
                )

            # Test live interruption (cancel_response during active Gemini generation)
            for frame_bytes in speech_frames:
                ws.send_bytes(_make_audio_pkt(seq, ts_us, frame_bytes))
                seq += 1
                ts_us += 32_000
            for _ in range(8):
                ws.send_bytes(_make_audio_pkt(seq, ts_us, b"\x00" * 1024))
                seq += 1
                ts_us += 32_000

            # Wait for inference_started then immediately send cancel_response
            while True:
                msg = ws.receive()
                if msg.get("text") is not None:
                    ev = json.loads(msg["text"])
                    if ev["type"] == "inference_started":
                        break
            t_cancel_req = time.perf_counter() * 1000.0
            ws.send_json({"type": "cancel_response", "reason": "live_test_interruption"})
            saw_stop = False
            saw_cancelled = False
            while not (saw_stop and saw_cancelled):
                msg = ws.receive()
                if msg.get("text") is not None:
                    ev = json.loads(msg["text"])
                    if ev["type"] == "stop_playback":
                        saw_stop = True
                    elif ev["type"] == "inference_cancelled":
                        saw_cancelled = True
            cancel_latency_ms = (time.perf_counter() * 1000.0) - t_cancel_req

        session_metrics = client.get(f"/api/session/{sid}").json()["metrics"]
    finally:
        client.delete(f"/api/session/{sid}")

    return {
        "turns": turn_summaries,
        "client_ttfab_summary": _pct_summary(client_ttfab_ms),
        "live_cancel_latency_ms": round(cancel_latency_ms, 2),
        "session_metrics": {
            "completed_utterances_count": session_metrics["completed_utterances_count"],
            "inference_turns_started": session_metrics["inference_turns_started"],
            "inference_turns_completed": session_metrics["inference_turns_completed"],
            "inference_turns_cancelled": session_metrics["inference_turns_cancelled"],
            "inference_errors": session_metrics["inference_errors"],
            "video_selection": session_metrics["video_selection"],
            "vlm_ttft": session_metrics["vlm_ttft"],
            "vlm_total": session_metrics["vlm_total"],
            "tts_ttfb": session_metrics["tts_ttfb"],
            "pipeline_first_audio_enqueue": session_metrics["pipeline_first_audio_enqueue"],
        },
    }


def main() -> None:
    load_dotenv(ROOT / ".env", override=False)
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY must be set in .env")

    pcm_speech = _generate_spoken_pcm16("Describe what is visible in front of you.")
    jpg_bytes = _make_scene_bytes("JPEG", variant=0)
    webp_bytes = _make_scene_bytes("WEBP", variant=1)

    direct = asyncio.run(verify_direct_gemini_multimodal(pcm_speech, jpg_bytes, webp_bytes))
    print("Direct Gemini complete:", direct["ttft_ms"], "ms", flush=True)
    e2e = run_e2e_pipeline_turns(pcm_speech, jpg_bytes, webp_bytes, num_turns=5)

    out = {"direct_gemini": direct, "e2e_gemini_mock_tts": e2e}
    out_path = ROOT / "reports" / "phase3_live_gemini_mock_tts.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
