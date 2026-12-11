"""Phase 4.3.2 benchmark: Moonshine Tiny Streaming ASR + Text-First pipeline on M1 CPU."""

import asyncio
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import sys
import time
from dotenv import load_dotenv
import numpy as np
from PIL import Image
from piper_tts import PiperVoice

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / ".env", override=False)

from app.inference.asr import ASRRequest, MoonshineASRProvider, clear_moonshine_cache
from app.inference.config import InferenceLimitsConfig, TTSConfig, VLMConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import GeminiTextLLMProvider
from app.inference.tts import PiperTTSProvider, clear_piper_voice_cache
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import PersistentGeminiVLMProvider
from app.main import OutgoingEventQueue
from app.session import AudioPacket, CompletedUtterance, SessionManager

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase4_3_2_benchmarks.json"


def _synth_16k_pcm16(voice: PiperVoice, text: str) -> bytes:
    pcm22k = b"".join(c.audio_int16_bytes for c in voice.synthesize(text))
    f22k = np.frombuffer(pcm22k, dtype="<i2").astype(np.float32) / 32768.0
    n16k = max(1, int(len(f22k) * 16000 / 22050))
    f16k = np.interp(np.linspace(0, len(f22k) - 1, n16k), np.arange(len(f22k)), f22k)
    return (np.clip(f16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _summarize(vals: list[float]) -> dict[str, object]:
    if not vals:
        return {"count": 0, "median_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    ordered = sorted(vals)
    n = len(ordered)
    return {
        "count": n,
        "median_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[min(n - 1, math.ceil(0.95 * (n - 1)))], 2),
        "p99_ms": round(ordered[min(n - 1, math.ceil(0.99 * (n - 1)))], 2),
        "max_ms": round(ordered[-1], 2),
    }


async def _bench_asr_case(provider: MoonshineASRProvider, label: str, pcm16: bytes, cancel_after_first: bool = False) -> dict[str, object]:
    cancel_ev = asyncio.Event() if cancel_after_first else None
    t0 = time.perf_counter_ns()
    first_partial_ms = None
    cancel_set_ns = None
    final_text = ""
    partials = 0
    async for ev in provider.transcribe_stream(
        ASRRequest("b", label, f"r-{label}", pcm16, 16000, 1, "en", cancel_event=cancel_ev)
    ):
        now = time.perf_counter_ns()
        if not ev.is_final:
            partials += 1
            if first_partial_ms is None:
                first_partial_ms = (now - t0) / 1e6
            if cancel_after_first and cancel_ev is not None and not cancel_ev.is_set():
                cancel_ev.set()
                cancel_set_ns = time.perf_counter_ns()
        else:
            final_text = ev.text
    end_ns = time.perf_counter_ns()
    total_ms = (end_ns - t0) / 1e6
    dur_ms = (len(pcm16) / (16000 * 2)) * 1000.0
    return {
        "case": label,
        "audio_duration_ms": round(dur_ms, 1),
        "first_partial_ms": round(first_partial_ms, 2) if first_partial_ms is not None else None,
        "final_ms": round(total_ms, 2),
        "rtf": round(total_ms / dur_ms, 4) if dur_ms > 0 else None,
        "partials": partials,
        "cancel_latency_ms": round((end_ns - cancel_set_ns) / 1e6, 2) if cancel_set_ns else None,
        "transcript": final_text,
    }


async def _bench_pipeline(gemini_key: str, gemini_model: str, speech_pcm: bytes) -> dict[str, object]:
    clear_piper_voice_cache()
    mgr = SessionManager()
    sess = mgr.create_session()
    outgoing = OutgoingEventQueue()
    vcm = VisualContextManager(max_age_us=30_000_000)
    vcm.update_context("A blue coffee mug on a wooden desk.", 900_000, 0)

    asr = MoonshineASRProvider(model_arch="tiny_streaming", language="en")
    llm = GeminiTextLLMProvider(api_key=gemini_key, model=gemini_model, timeout_s=15.0)
    tts = PiperTTSProvider(TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL), piper_chunk_bytes=8192))
    vlm = PersistentGeminiVLMProvider(VLMConfig(provider="gemini_persistent", gemini_api_key=gemini_key, gemini_model=gemini_model))

    first_audio_ns: dict[str, int] = {}
    events_log: list[dict[str, object]] = []

    async def _enq(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
        if ce.is_set() or not sess.playback.is_turn_valid(item.turn_id):
            return False
        if not item.is_final and item.turn_id not in first_audio_ns:
            first_audio_ns[item.turn_id] = time.perf_counter_ns()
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

    arr = np.frombuffer(speech_pcm, dtype="<i2")
    pkts = [
        AudioPacket(
            sequence=idx,
            timestamp_us=1_500_000 + idx * 32_000,
            pcm_bytes=arr[off : off + 512].tobytes(),
            samples_int16=arr[off : off + 512],
            samples_float32=arr[off : off + 512].astype(np.float32) / 32768.0,
        )
        for idx, off in enumerate(range(0, len(arr) - (len(arr) % 512), 512))
    ]

    turns = []
    failures = []
    for i in range(6):
        utt = CompletedUtterance(
            session_id=sess.session_id,
            utterance_id=i + 1,
            frames=list(pkts),
            preroll_frames=0,
            start_timestamp_us=1_500_000,
            end_timestamp_us=1_500_000 + len(pkts) * 32_000,
            start_sequence=0,
            end_sequence=len(pkts) - 1,
            reason="hangover_complete",
            incomplete=False,
        )
        t0 = time.perf_counter_ns()
        tid = await coord.handle_utterance(utt)
        deadline = time.monotonic() + 20.0
        while (sess.metrics.inference_turns_completed + sess.metrics.inference_errors) < (i + 1) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        err_ev = next((e for e in events_log if e.get("type") == "inference_error" and e.get("turn_id") == tid), None)
        if err_ev:
            failures.append({"turn": i + 1, "error": err_ev.get("error")})
        else:
            fa = first_audio_ns.get(tid)
            turns.append({"turn": i + 1, "cold": i == 0, "ttfab_ms": round((fa - t0) / 1e6, 2) if fa else None})

    await coord.stop()
    m = sess.metrics.to_dict()
    mgr.delete_session(sess.session_id)
    warm_vals = [t["ttfab_ms"] for t in turns if not t["cold"] and t["ttfab_ms"] is not None]
    return {
        "scenario": "C_moonshine_asr_gemini_text_llm_piper_tts",
        "turns": turns,
        "failures": failures,
        "warm_ttfab": _summarize(warm_vals),
        "stage_metrics": {
            "llm_ttft": m["vlm_ttft"],
            "llm_first_sentence": m["vlm_first_sentence"],
            "tts_synthesis_ttfb": m["tts_synthesis_ttfb"],
            "turn_stage_traces": m["turn_stage_traces"],
        },
    }


async def main() -> None:
    clear_moonshine_cache()
    voice = PiperVoice.load(str(PIPER_MODEL))
    short_pcm = _synth_16k_pcm16(voice, "Turn on the light.")
    long_pcm = _synth_16k_pcm16(
        voice,
        "Can you describe the objects sitting on my wooden desk right next to the laptop and tell me what color the coffee mug is?",
    )
    silence_pcm = np.zeros(16000, dtype="<i2").tobytes()
    rng = np.random.default_rng(42)
    noise_pcm = (rng.normal(0, 0.01, 16000) * 32767.0).astype("<i2").tobytes()

    asr = MoonshineASRProvider(model_arch="tiny_streaming", language="en")
    t_init = time.perf_counter_ns()
    await asr._get_transcriber("en")
    init_ms = round((time.perf_counter_ns() - t_init) / 1e6, 2)

    asr_cases = [
        await _bench_asr_case(asr, "short_command", short_pcm),
        await _bench_asr_case(asr, "long_command", long_pcm),
        await _bench_asr_case(asr, "silence", silence_pcm),
        await _bench_asr_case(asr, "background_noise", noise_pcm),
        await _bench_asr_case(asr, "cancel_after_first_partial", long_pcm, cancel_after_first=True),
    ]
    warm_turns = [await _bench_asr_case(asr, f"warm_{i}", short_pcm) for i in range(1, 6)]

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    pipeline_res = None
    if gemini_key:
        pipeline_res = await _bench_pipeline(gemini_key, gemini_model, short_pcm)

    max_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)
    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "moonshine_arch": "tiny_streaming",
        "moonshine_cold_init_ms": init_ms,
        "peak_rss_mb": max_rss_mb,
        "asr_cases": asr_cases,
        "asr_warm_5_turns": {
            "turns": warm_turns,
            "first_partial_summary": _summarize([t["first_partial_ms"] for t in warm_turns if t["first_partial_ms"] is not None]),
            "final_summary": _summarize([t["final_ms"] for t in warm_turns if t["final_ms"] is not None]),
        },
        "pipeline_c_moonshine_gemini_piper": pipeline_res,
        "baselines": {
            "A_persistent_gemini_vlm_piper_testclient_warm_ms": 1521.94,
            "A_persistent_gemini_vlm_piper_chrome157_warm_ms": 4176.55,
            "B_gemini_asr_gemini_llm_piper_warm_ms": 5166.73,
            "D_openai_compatible_text_llm": "unconfigured (TEXT_LLM_API_KEY unset)",
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
