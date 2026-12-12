"""Phase 4.2.3 benchmark: Text-first architecture (ASR -> TextLLM + VisualContext -> Piper TTS)."""

import asyncio
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / ".env", override=False)

from app.inference.asr import GeminiASRProvider, MockASRProvider
from app.inference.config import InferenceLimitsConfig, TTSConfig, VLMConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import GeminiTextLLMProvider, MockTextLLMProvider
from app.inference.tts import PiperTTSProvider, clear_piper_voice_cache
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import PersistentGeminiVLMProvider
from app.main import OutgoingEventQueue
from app.session import AudioPacket, CompletedUtterance, SessionManager
from app.video.frame_buffer import VideoFrame
import numpy as np

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase4_2_3_results.json"


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 240), color=rgb).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _make_speech_like_pkt(seq: int, ts_us: int) -> AudioPacket:
    arr = (np.sin(np.linspace(0, 8 * np.pi, 512)) * 9000).astype(np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=ts_us,
        pcm_bytes=arr.tobytes(),
        samples_int16=arr,
        samples_float32=arr.astype(np.float32) / 32768.0,
    )


def _summarize_ms(values: list[float]) -> dict[str, object]:
    if not values:
        return {"count": 0, "median_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    ordered = sorted(values)
    n = len(ordered)
    p95_idx = min(n - 1, math.ceil(0.95 * (n - 1)))
    p99_idx = min(n - 1, math.ceil(0.99 * (n - 1)))
    return {
        "count": n,
        "median_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
        "p99_ms": round(ordered[p99_idx], 2),
        "max_ms": round(ordered[-1], 2),
    }


async def _run_text_first_bench(
    name: str,
    live: bool,
    num_turns: int,
    gemini_key: str,
    gemini_model: str,
) -> dict[str, object]:
    clear_piper_voice_cache()
    mgr = SessionManager()
    sess = mgr.create_session()
    outgoing = OutgoingEventQueue()
    vcm = VisualContextManager(max_age_us=15_000_000)

    vlm = PersistentGeminiVLMProvider(
        VLMConfig(provider="gemini_persistent", gemini_api_key=gemini_key, gemini_model=gemini_model)
    )
    if live:
        asr = GeminiASRProvider(api_key=gemini_key, model=gemini_model, timeout_s=15.0)
        llm = GeminiTextLLMProvider(api_key=gemini_key, model=gemini_model, timeout_s=15.0)
    else:
        asr = MockASRProvider("What color is the object on the desk?")
        llm = MockTextLLMProvider()

    tts = PiperTTSProvider(
        TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL), piper_chunk_bytes=8192)
    )
    # Pre-warm Piper once for warm measurement fairness, or measure turn 1 as cold
    first_audio_times: dict[str, int] = {}
    events_log: list[dict[str, object]] = []

    async def _enq(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
        if ce.is_set() or not sess.playback.is_turn_valid(item.turn_id):
            return False
        if not item.is_final and item.turn_id not in first_audio_times:
            first_audio_times[item.turn_id] = time.perf_counter_ns()
        return True

    coord = TextFirstInferenceCoordinator(
        session=sess,
        asr_provider=asr,
        text_llm_provider=llm,
        tts_provider=tts,
        vlm_provider=vlm,
        dispatch_json=events_log.append,
        enqueue_binary_audio=_enq,
        purge_turn_audio=lambda tseq: outgoing.purge_turn_audio_nowait(tseq, sess),
        limits=InferenceLimitsConfig(),
        visual_context=vcm,
    )
    coord.start()

    # Seed initial scene + analyze once (decoupled from spoken turns)
    visual_refresh_events: list[dict[str, object]] = []
    sess.video_buffer.push(
        VideoFrame(sequence=0, timestamp_us=900_000, payload=_make_jpeg((30, 100, 220)), width=320, height=240, encoding="jpeg")
    )
    if live:
        try:
            res_ctx = await vcm.refresh_now(sess, vlm, end_timestamp_us=900_000)
            visual_refresh_events.append({"turn": 0, "ok": res_ctx is not None, "description": res_ctx.description if res_ctx else None})
        except Exception as exc:
            visual_refresh_events.append({"turn": 0, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    else:
        vcm.update_context("a blue object on a surface", 900_000, 0)

    turns_out: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    ts_us = 1_500_000
    for i in range(num_turns):
        # On turn 4 (index 3), simulate a scene change and refresh visual context
        if i == 3:
            sess.video_buffer.push(
                VideoFrame(sequence=1, timestamp_us=ts_us - 50_000, payload=_make_jpeg((220, 40, 40)), width=320, height=240, encoding="jpeg")
            )
            if live:
                try:
                    res_ctx = await vcm.refresh_now(sess, vlm, end_timestamp_us=ts_us - 50_000)
                    visual_refresh_events.append({"turn": i + 1, "ok": res_ctx is not None, "description": res_ctx.description if res_ctx else None})
                except Exception as exc:
                    visual_refresh_events.append({"turn": i + 1, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
            else:
                vcm.update_context("a bright red object", ts_us - 50_000, 1)

        utt = CompletedUtterance(
            session_id=sess.session_id,
            utterance_id=i + 1,
            frames=[_make_speech_like_pkt(j, ts_us + j * 32_000) for j in range(10)],
            preroll_frames=0,
            start_timestamp_us=ts_us,
            end_timestamp_us=ts_us + 288_000,
            start_sequence=0,
            end_sequence=9,
            reason="hangover_complete",
            incomplete=False,
        )
        ts_us += 1_000_000
        t0_ns = time.perf_counter_ns()
        tid = await coord.handle_utterance(utt)
        deadline = time.monotonic() + 20.0
        while (
            sess.metrics.inference_turns_completed + sess.metrics.inference_errors
        ) < (i + 1) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

        err_ev = next((e for e in events_log if e.get("type") == "inference_error" and e.get("turn_id") == tid), None)
        if err_ev is not None:
            failures.append({"turn": i + 1, "error": err_ev.get("error")})
        else:
            fa_ns = first_audio_times.get(tid)
            ttfab = round((fa_ns - t0_ns) / 1e6, 2) if fa_ns else None
            turns_out.append({"turn": i + 1, "cold": i == 0, "ttfab_ms": ttfab})

    await coord.stop()
    m = sess.metrics.to_dict()
    mgr.delete_session(sess.session_id)

    warm_vals = [t["ttfab_ms"] for t in turns_out if not t["cold"] and t["ttfab_ms"] is not None]
    all_vals = [t["ttfab_ms"] for t in turns_out if t["ttfab_ms"] is not None]
    return {
        "scenario": name,
        "live": live,
        "turns": turns_out,
        "failures": failures,
        "visual_refresh_events": visual_refresh_events,
        "all_ttfab": _summarize_ms(all_vals),
        "warm_ttfab": _summarize_ms(warm_vals),
        "stage_metrics": {
            "vlm_or_llm_ttft": m["vlm_ttft"],
            "vlm_or_llm_first_sentence": m["vlm_first_sentence"],
            "tts_synthesis_ttfb": m["tts_synthesis_ttfb"],
            "pipeline_first_audio_enqueue": m["pipeline_first_audio_enqueue"],
            "turn_stage_traces": m["turn_stage_traces"],
        },
    }


async def main() -> None:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

    scenarios = [
        await _run_text_first_bench("C_mock_asr_mock_llm_piper_tts", False, 6, gemini_key or "dummy", gemini_model)
    ]
    if gemini_key:
        scenarios.append(
            await _run_text_first_bench("C_live_gemini_asr_gemini_llm_piper_tts", True, 6, gemini_key, gemini_model)
        )

    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "gemini_model": gemini_model,
        "piper_model": PIPER_MODEL.name,
        "baselines": {
            "A_gemini_rest_piper_warm_ttfab_ms": 1662.53,
            "B_gemini_persistent_piper_warm_ttfab_ms": 1521.94,
        },
        "scenarios": scenarios,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
