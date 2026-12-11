"""Phase 4.3.4 end-to-end benchmark: pre-warming, tail-latency breakdown, and baselines."""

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
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from piper_tts import PiperVoice

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / ".env", override=True)

from app.inference.asr import MockASRProvider, MoonshineASRProvider, clear_moonshine_cache
from app.inference.config import InferenceConfig, InferenceLimitsConfig, TTSConfig, VLMConfig
from app.inference.pipeline import QueuedBinaryAudio, SessionInferenceCoordinator
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import MockTextLLMProvider, OpenAICompatibleTextLLMProvider
from app.inference.tts import PiperTTSProvider, clear_piper_voice_cache
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider, PersistentGeminiVLMProvider
from app.main import app
from app.session import AudioPacket, CompletedUtterance, SessionManager
from app.video.frame_buffer import VideoFrame

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase4_3_4_benchmarks.json"

PROMPTS = [
    ("Turn on the desk lamp.", "A wooden desk with a silver laptop, a ceramic mug, and a black desk lamp."),
    ("What is next to the laptop?", "A wooden desk with a silver laptop, a ceramic mug, and a black desk lamp."),
    ("Tell me a short fun fact about Mars.", "A person sitting in a home office."),
    ("How many objects are on the table?", "A dining table with two plates, a water bottle, and a red notebook."),
    ("What color is the notebook?", "A dining table with two plates, a water bottle, and a red notebook."),
    ("Give me one tip to stay focused while studying.", "A person sitting at a desk with an open book."),
    ("Is the room well lit right now?", "A brightly lit living room with a green plant near the window."),
    ("What plant is near the window?", "A brightly lit living room with a green plant near the window."),
    ("Remind me what color the notebook was.", "A dining table with two plates, a water bottle, and a red notebook."),
    ("Summarize what you see in one sentence.", "A silver laptop, a ceramic mug, and a black desk lamp."),
    ("Say goodbye briefly.", "A person waving at the webcam."),
]


def _synth_16k_pcm16(voice: PiperVoice, text: str) -> bytes:
    pcm22k = b"".join(c.audio_int16_bytes for c in voice.synthesize(text))
    f22k = np.frombuffer(pcm22k, dtype="<i2").astype(np.float32) / 32768.0
    n16k = max(1, int(len(f22k) * 16000 / 22050))
    f16k = np.interp(np.linspace(0, len(f22k) - 1, n16k), np.arange(len(f22k)), f22k)
    return (np.clip(f16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _packets_from_pcm(pcm16: bytes, start_ts_us: int) -> tuple[list[AudioPacket], int]:
    pkts: list[AudioPacket] = []
    ts = start_ts_us
    seq = 0
    for off in range(0, len(pcm16), 1024):
        chunk = pcm16[off : off + 1024]
        if len(chunk) < 1024:
            chunk = chunk + b"\x00" * (1024 - len(chunk))
        arr = np.frombuffer(chunk, dtype="<i2")
        pkts.append(
            AudioPacket(
                sequence=seq,
                timestamp_us=ts,
                pcm_bytes=chunk,
                samples_int16=arr,
                samples_float32=arr.astype(np.float32) / 32768.0,
            )
        )
        seq += 1
        ts += 32_000
    return pkts, ts


def _summarize(vals: list[float]) -> dict[str, object]:
    if not vals:
        return {"count": 0, "median_ms": None, "p95_ms": None, "max_ms": None}
    ordered = sorted(vals)
    n = len(ordered)
    p95 = ordered[min(n - 1, math.ceil(0.95 * (n - 1)))]
    return {
        "count": n,
        "median_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(p95, 2),
        "p95_note": "n<5" if n < 5 else "ok",
        "max_ms": round(ordered[-1], 2),
    }


def _make_jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 240), color=(35, 110, 210)).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


async def _run_text_first_scenario(
    label: str,
    asr_provider,
    text_llm_provider,
    tts_provider,
    prewarm: bool,
    prompts_pcm: list[tuple[str, str, bytes]],
) -> dict[str, object]:
    prewarm_ms: float | None = None
    rss_before = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)
    if prewarm:
        t_pw = time.perf_counter_ns()
        if hasattr(asr_provider, "prewarm"):
            await asr_provider.prewarm()
        if hasattr(tts_provider, "prewarm"):
            await tts_provider.prewarm()
        prewarm_ms = round((time.perf_counter_ns() - t_pw) / 1e6, 2)
    rss_after = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)

    sm = SessionManager()
    session = sm.create_session()
    vcm = VisualContextManager(max_age_us=10_000_000)
    events: list[dict[str, object]] = []
    first_audio_ns: dict[str, int] = {}
    last_audio_ns: dict[str, int] = {}

    async def _enq(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
        if ce.is_set() or not session.playback.is_turn_valid(item.turn_id):
            return False
        if not item.is_final and item.turn_id not in first_audio_ns:
            first_audio_ns[item.turn_id] = time.perf_counter_ns()
        if item.is_final:
            last_audio_ns[item.turn_id] = time.perf_counter_ns()
        return True

    coord = TextFirstInferenceCoordinator(
        session=session,
        asr_provider=asr_provider,
        text_llm_provider=text_llm_provider,
        tts_provider=tts_provider,
        vlm_provider=MockVLMProvider(["unused"]),
        dispatch_json=lambda ev: events.append(ev),
        enqueue_binary_audio=_enq,
        purge_turn_audio=lambda _seq: 0,
        limits=InferenceLimitsConfig(),
        visual_context=vcm,
    )
    coord.start()

    turns_out: list[dict[str, object]] = []
    try:
        for idx, (prompt_txt, visual_txt, pcm16) in enumerate(prompts_pcm, start=1):
            pkts, end_ts = _packets_from_pcm(pcm16, idx * 10_000_000)
            vcm.update_context(visual_txt, captured_timestamp_us=end_ts - 100_000, frame_sequence=idx)
            utt = CompletedUtterance(
                session_id=session.session_id,
                utterance_id=idx,
                frames=pkts,
                preroll_frames=0,
                start_timestamp_us=idx * 10_000_000,
                end_timestamp_us=end_ts,
                start_sequence=0,
                end_sequence=len(pkts) - 1,
                reason="hangover_complete",
                incomplete=False,
                completed_at_ns=time.perf_counter_ns(),
            )
            ev_idx = len(events)
            turn_id = f"turn_{idx:03d}"
            await coord.handle_utterance(utt)
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                turn_evs = events[ev_idx:]
                if turn_id in last_audio_ns or any(e.get("type") == "inference_error" for e in turn_evs):
                    break
                await asyncio.sleep(0.01)

            turn_evs = events[ev_idx:]
            err_ev = next((e for e in turn_evs if e.get("type") == "inference_error"), None)
            if err_ev is not None:
                turns_out.append({"turn": idx, "ok": False, "error": err_ev.get("error")})
                continue
            tts_done = next((e for e in turn_evs if e.get("type") == "tts_completed"), {})
            stages = tts_done.get("stage_timings_ms") or {}
            ttfab_ms = (
                round((first_audio_ns[turn_id] - utt.completed_at_ns) / 1e6, 2)
                if turn_id in first_audio_ns
                else None
            )
            turns_out.append(
                {
                    "turn": idx,
                    "ok": True,
                    "ttfab_ms": ttfab_ms,
                    "stages_ms": stages,
                }
            )
            await asyncio.sleep(0.15)

        # Barge-in check
        pkts_b, end_b = _packets_from_pcm(prompts_pcm[2][2], 999_000_000)
        utt_b = CompletedUtterance(
            session_id=session.session_id,
            utterance_id=999,
            frames=pkts_b,
            preroll_frames=0,
            start_timestamp_us=999_000_000,
            end_timestamp_us=end_b,
            start_sequence=0,
            end_sequence=len(pkts_b) - 1,
            reason="hangover_complete",
            incomplete=False,
            completed_at_ns=time.perf_counter_ns(),
        )
        await coord.handle_utterance(utt_b)
        await asyncio.sleep(0.05)
        c0 = time.perf_counter_ns()
        cancelled = coord.cancel_active_turn("barge_in")
        cancel_ms = round((time.perf_counter_ns() - c0) / 1e6, 3)
    finally:
        await coord.stop()

    ok = [t for t in turns_out if t["ok"]]
    warm = ok[1:] if len(ok) > 1 else ok
    return {
        "label": label,
        "prewarm_enabled": prewarm,
        "prewarm_ms": prewarm_ms,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "turns_attempted": len(prompts_pcm),
        "turns_succeeded": len(ok),
        "cold_ttfab_ms": ok[0]["ttfab_ms"] if ok else None,
        "warm_ttfab_summary": _summarize([float(t["ttfab_ms"]) for t in warm if t["ttfab_ms"] is not None]),
        "warm_llm_ttft_summary": _summarize(
            [float(t["stages_ms"]["llm_ttft_ms"]) for t in warm if t.get("stages_ms", {}).get("llm_ttft_ms") is not None]
        ),
        "warm_llm_first_sentence_summary": _summarize(
            [float(t["stages_ms"]["llm_first_sentence_ms"]) for t in warm if t.get("stages_ms", {}).get("llm_first_sentence_ms") is not None]
        ),
        "warm_asr_final_summary": _summarize(
            [float(t["stages_ms"]["asr_final_ms"]) for t in warm if t.get("stages_ms", {}).get("asr_final_ms") is not None]
        ),
        "warm_tts_ttfb_summary": _summarize(
            [float(t["stages_ms"]["tts_synthesis_ttfb_ms"]) for t in warm if t.get("stages_ms", {}).get("tts_synthesis_ttfb_ms") is not None]
        ),
        "barge_in_cancelled": cancelled,
        "barge_in_cancel_ms": cancel_ms,
        "turns": turns_out,
    }


async def _run_multimodal_scenario(
    gemini_key: str,
    prompts_pcm: list[tuple[str, str, bytes]],
) -> dict[str, object]:
    sm = SessionManager()
    session = sm.create_session()
    jpeg = _make_jpeg()
    vlm = PersistentGeminiVLMProvider(
        config=VLMConfig(
            provider="gemini_persistent",
            gemini_api_key=gemini_key,
            gemini_model="gemini-3.5-flash-lite",
            timeout_s=15.0,
        )
    )
    tts = PiperTTSProvider(config=TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL)))
    events: list[dict[str, object]] = []
    first_audio_ns: dict[str, int] = {}
    last_audio_ns: dict[str, int] = {}

    async def _enq(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
        if ce.is_set() or not session.playback.is_turn_valid(item.turn_id):
            return False
        if not item.is_final and item.turn_id not in first_audio_ns:
            first_audio_ns[item.turn_id] = time.perf_counter_ns()
        if item.is_final:
            last_audio_ns[item.turn_id] = time.perf_counter_ns()
        return True

    coord = SessionInferenceCoordinator(
        session=session,
        vlm_provider=vlm,
        tts_provider=tts,
        dispatch_json=lambda ev: events.append(ev) or True,
        enqueue_binary_audio=_enq,
        purge_turn_audio=lambda _seq: 0,
        limits=InferenceLimitsConfig(),
    )
    coord.start()
    turns_out: list[dict[str, object]] = []
    try:
        for idx, (_p, _v, pcm16) in enumerate(prompts_pcm[:5], start=1):
            pkts, end_ts = _packets_from_pcm(pcm16, idx * 10_000_000)
            session.video_buffer.push(
                VideoFrame(
                    sequence=idx,
                    timestamp_us=end_ts - 100_000,
                    width=320,
                    height=240,
                    encoding="image/jpeg",
                    payload=jpeg,
                )
            )
            utt = CompletedUtterance(
                session_id=session.session_id,
                utterance_id=idx,
                frames=pkts,
                preroll_frames=0,
                start_timestamp_us=idx * 10_000_000,
                end_timestamp_us=end_ts,
                start_sequence=0,
                end_sequence=len(pkts) - 1,
                reason="hangover_complete",
                incomplete=False,
                completed_at_ns=time.perf_counter_ns(),
            )
            ev_idx = len(events)
            turn_id = f"turn_{idx:03d}"
            await coord.handle_utterance(utt)
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                turn_evs = events[ev_idx:]
                if turn_id in last_audio_ns or any(e.get("type") == "inference_error" for e in turn_evs):
                    break
                await asyncio.sleep(0.01)
            turn_evs = events[ev_idx:]
            err_ev = next((e for e in turn_evs if e.get("type") == "inference_error"), None)
            if err_ev is not None:
                turns_out.append({"turn": idx, "ok": False, "error": err_ev.get("error")})
                continue
            ttfab_ms = (
                round((first_audio_ns[turn_id] - utt.completed_at_ns) / 1e6, 2)
                if turn_id in first_audio_ns
                else None
            )
            turns_out.append({"turn": idx, "ok": True, "ttfab_ms": ttfab_ms})
            await asyncio.sleep(0.15)
    finally:
        await coord.stop()

    ok = [t for t in turns_out if t["ok"]]
    warm = ok[1:] if len(ok) > 1 else ok
    return {
        "label": "C_persistent_gemini_vlm_piper",
        "turns_attempted": 5,
        "turns_succeeded": len(ok),
        "cold_ttfab_ms": ok[0]["ttfab_ms"] if ok else None,
        "warm_ttfab_summary": _summarize([float(t["ttfab_ms"]) for t in warm if t["ttfab_ms"] is not None]),
        "turns": turns_out,
    }


def _measure_lifespan_prewarm() -> dict[str, object]:
    clear_moonshine_cache()
    clear_piper_voice_cache()
    old_env = {
        k: os.environ.get(k)
        for k in ("PIPELINE_MODE", "ASR_PROVIDER", "TTS_PROVIDER", "PIPER_MODEL_PATH", "PREWARM_ASR", "PREWARM_TTS")
    }
    try:
        os.environ["PIPELINE_MODE"] = "text_first"
        os.environ["ASR_PROVIDER"] = "moonshine"
        os.environ["TTS_PROVIDER"] = "piper"
        os.environ["PIPER_MODEL_PATH"] = str(PIPER_MODEL)
        os.environ["PREWARM_ASR"] = "true"
        os.environ["PREWARM_TTS"] = "true"
        with TestClient(app) as client:
            health = client.get("/health").json()
            return health.get("prewarm_stats") or {}
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


async def main() -> None:
    cfg = InferenceConfig.from_env()
    groq_key = cfg.text_llm_api_key
    gemini_key = cfg.vlm.gemini_api_key
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY / TEXT_LLM_API_KEY is required")

    voice = PiperVoice.load(str(PIPER_MODEL))
    prompts_pcm = [(p, v, _synth_16k_pcm16(voice, p)) for p, v in PROMPTS]

    # Scenario A: Cold (no pre-warming)
    clear_moonshine_cache()
    clear_piper_voice_cache()
    scen_a = await _run_text_first_scenario(
        label="A_moonshine_groq_qwen_piper_no_prewarm",
        asr_provider=MoonshineASRProvider(model_path=cfg.moonshine_model_path, model_arch=cfg.moonshine_model_arch, language=cfg.asr_language),
        text_llm_provider=OpenAICompatibleTextLLMProvider(
            base_url=cfg.text_llm_base_url or "https://api.groq.com/openai/v1",
            api_key=groq_key,
            model="qwen/qwen3.8-27b",
            timeout_s=cfg.text_llm_timeout_s,
            max_tokens=cfg.text_llm_max_tokens,
        ),
        tts_provider=PiperTTSProvider(config=TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL))),
        prewarm=False,
        prompts_pcm=prompts_pcm,
    )

    # Scenario B: With pre-warming (cleared caches first so prewarm measures real cold load)
    clear_moonshine_cache()
    clear_piper_voice_cache()
    scen_b = await _run_text_first_scenario(
        label="B_moonshine_groq_qwen_piper_with_prewarm",
        asr_provider=MoonshineASRProvider(model_path=cfg.moonshine_model_path, model_arch=cfg.moonshine_model_arch, language=cfg.asr_language),
        text_llm_provider=OpenAICompatibleTextLLMProvider(
            base_url=cfg.text_llm_base_url or "https://api.groq.com/openai/v1",
            api_key=groq_key,
            model="qwen/qwen3.8-27b",
            timeout_s=cfg.text_llm_timeout_s,
            max_tokens=cfg.text_llm_max_tokens,
        ),
        tts_provider=PiperTTSProvider(config=TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL))),
        prewarm=True,
        prompts_pcm=prompts_pcm,
    )

    # Scenario C: Persistent Gemini VLM + Piper (5 turns)
    scen_c = await _run_multimodal_scenario(gemini_key, prompts_pcm) if gemini_key else {"skipped": "no GEMINI_API_KEY"}

    # Scenario D: Mock ASR + Mock LLM + Piper (5 turns)
    scen_d = await _run_text_first_scenario(
        label="D_mock_asr_mock_llm_piper",
        asr_provider=MockASRProvider("What is on my desk?"),
        text_llm_provider=MockTextLLMProvider(),
        tts_provider=PiperTTSProvider(config=TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL))),
        prewarm=True,
        prompts_pcm=prompts_pcm[:5],
    )

    lifespan_stats = _measure_lifespan_prewarm()
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)

    report = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "peak_rss_mb": peak_rss_mb,
        },
        "fastapi_lifespan_prewarm": lifespan_stats,
        "scenarios": {
            "A_no_prewarm": scen_a,
            "B_with_prewarm": scen_b,
            "C_persistent_gemini_vlm": scen_c,
            "D_mock_local_piper": scen_d,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", OUT_PATH)


if __name__ == "__main__":
    asyncio.run(main())
