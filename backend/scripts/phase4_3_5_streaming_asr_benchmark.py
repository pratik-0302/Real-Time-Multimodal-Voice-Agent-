"""Phase 4.3.5 benchmark: Batch vs True Incremental Moonshine Streaming ASR + Groq Qwen + Piper."""

import asyncio
import json
import math
from pathlib import Path
import platform
import resource
import statistics
import sys
import time
from dotenv import load_dotenv
import numpy as np
from piper_tts import PiperVoice

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / ".env", override=True)

from app.inference.asr import (
    ASRRequest,
    MockASRProvider,
    MoonshineASRProvider,
    clear_moonshine_cache,
)
from app.inference.config import InferenceConfig, InferenceLimitsConfig, TTSConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import MockTextLLMProvider, OpenAICompatibleTextLLMProvider
from app.inference.tts import PiperTTSProvider, clear_piper_voice_cache
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider
from app.session import AudioPacket, CompletedUtterance, SessionManager

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase4_3_5_benchmarks.json"

PROMPTS_20 = [
    ("Turn on the desk lamp.", "A wooden desk with a silver laptop, a ceramic mug, and a black desk lamp."),
    ("What is next to the laptop?", "A wooden desk with a silver laptop, a ceramic mug, and a black desk lamp."),
    ("Tell me a short fun fact about Mars.", "A person sitting in a home office."),
    ("How many objects are on the table?", "A dining table with two plates, a water bottle, and a red notebook."),
    ("What color is the notebook?", "A dining table with two plates, a water bottle, and a red notebook."),
    ("Give me one tip to stay focused while studying.", "A person sitting at a desk with an open book."),
    ("Is the room well lit right now?", "A brightly lit living room with a green plant near the window."),
    ("What plant is near the window?", "A brightly lit living room with a green plant near the window."),
    ("Explain briefly why the sky looks blue during the day.", "A window overlooking a clear blue sky."),
    ("Say goodbye briefly.", "A person waving at the webcam."),
    ("What is the capital of France?", "A home office desk."),
    ("Name two planets smaller than Earth.", "A home office desk."),
    ("How does a microwave heat food so quickly?", "A kitchen counter with a microwave."),
    ("What is the fastest land animal?", "A living room."),
    ("Give me a quick two-sentence summary of photosynthesis.", "A green houseplant near a window."),
    ("Remind me what color the notebook was earlier.", "A dining table with a red notebook."),
    ("What should I drink to stay hydrated?", "A water bottle on a desk."),
    ("Count from one to five quickly.", "A home office."),
    ("Why do leaves change color in autumn?", "Trees outside a window."),
    ("Thank you, wrap up in one short sentence.", "A person smiling at the camera."),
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
    # Append 8 silent hangover frames (256ms) just like real VAD hangover
    zero = b"\x00" * 1024
    zarr = np.zeros(512, dtype="<i2")
    zf32 = np.zeros(512, dtype=np.float32)
    for _ in range(8):
        pkts.append(
            AudioPacket(
                sequence=seq,
                timestamp_us=ts,
                pcm_bytes=zero,
                samples_int16=zarr,
                samples_float32=zf32,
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


async def _run_scenario(
    label: str,
    incremental: bool,
    asr_provider,
    text_llm_provider,
    tts_provider,
    prompts_pcm: list[tuple[str, str, bytes]],
) -> dict[str, object]:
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
            ev_idx = len(events)
            turn_id = f"turn_{idx:03d}"

            if incremental:
                # Stream frames incrementally at 32ms cadence (just like real-time mic ingestion!)
                coord.on_speech_start(pkts[:3])
                for p in pkts[3:-1]:
                    await asyncio.sleep(0.008)  # fast-paced incremental feed with event-loop yields
                    coord.on_speech_frames([p])
                coord.on_speech_end([pkts[-1]])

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
            await coord.handle_utterance(utt)
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                turn_evs = events[ev_idx:]
                if turn_id in last_audio_ns or any(e.get("type") == "inference_error" for e in turn_evs):
                    break
                await asyncio.sleep(0.005)

            turn_evs = events[ev_idx:]
            err_ev = next((e for e in turn_evs if e.get("type") == "inference_error"), None)
            if err_ev is not None:
                turns_out.append({"turn": idx, "ok": False, "error": err_ev.get("error")})
                continue
            tts_done = next((e for e in turn_evs if e.get("type") == "tts_completed"), {})
            asr_final_ev = next((e for e in turn_evs if e.get("type") == "asr_final"), {})
            partials = [e for e in turn_evs if e.get("type") == "asr_partial"]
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
                    "prompt": prompt_txt,
                    "transcript": asr_final_ev.get("text", ""),
                    "partials_count": len(partials),
                    "ttfab_ms": ttfab_ms,
                    "stages_ms": stages,
                }
            )
            await asyncio.sleep(0.1)
    finally:
        await coord.stop()

    ok = [t for t in turns_out if t["ok"]]
    return {
        "label": label,
        "incremental": incremental,
        "turns_attempted": len(prompts_pcm),
        "turns_succeeded": len(ok),
        "ttfab_summary": _summarize([float(t["ttfab_ms"]) for t in ok if t["ttfab_ms"] is not None]),
        "asr_finalization_summary": _summarize(
            [float(t["stages_ms"]["asr_finalization_ms"]) for t in ok if t.get("stages_ms", {}).get("asr_finalization_ms") is not None]
        ),
        "llm_ttft_summary": _summarize(
            [float(t["stages_ms"]["llm_ttft_ms"]) for t in ok if t.get("stages_ms", {}).get("llm_ttft_ms") is not None]
        ),
        "llm_first_sentence_summary": _summarize(
            [float(t["stages_ms"]["llm_first_sentence_ms"]) for t in ok if t.get("stages_ms", {}).get("llm_first_sentence_ms") is not None]
        ),
        "tts_ttfb_summary": _summarize(
            [float(t["stages_ms"]["tts_synthesis_ttfb_ms"]) for t in ok if t.get("stages_ms", {}).get("tts_synthesis_ttfb_ms") is not None]
        ),
        "turns": turns_out,
    }


async def main() -> None:
    cfg = InferenceConfig.from_env()
    groq_key = cfg.text_llm_api_key
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY / TEXT_LLM_API_KEY is required")

    voice = PiperVoice.load(str(PIPER_MODEL))
    prompts_pcm = [(p, v, _synth_16k_pcm16(voice, p)) for p, v in PROMPTS_20]

    asr = MoonshineASRProvider(
        model_path=cfg.moonshine_model_path,
        model_arch=cfg.moonshine_model_arch,
        language=cfg.asr_language,
    )
    await asr.prewarm()
    tts = PiperTTSProvider(config=TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL)))
    await tts.prewarm()
    llm = OpenAICompatibleTextLLMProvider(
        base_url=cfg.text_llm_base_url or "https://api.groq.com/openai/v1",
        api_key=groq_key,
        model="qwen/qwen3.8-27b",
        timeout_s=cfg.text_llm_timeout_s,
        max_tokens=cfg.text_llm_max_tokens,
    )

    print("Running A (batch Moonshine + Groq Qwen + Piper, 20 turns)...", flush=True)
    scen_a = await _run_scenario("A_batch_moonshine_groq_qwen_piper", False, asr, llm, tts, prompts_pcm)
    print("  A:", scen_a["ttfab_summary"], "asr_final:", scen_a["asr_finalization_summary"], flush=True)

    print("Running B (incremental Moonshine + Groq Qwen + Piper, 20 turns)...", flush=True)
    scen_b = await _run_scenario("B_incremental_moonshine_groq_qwen_piper", True, asr, llm, tts, prompts_pcm)
    print("  B:", scen_b["ttfab_summary"], "asr_final:", scen_b["asr_finalization_summary"], flush=True)

    print("Running C (Mock ASR + Mock LLM + Piper, 5 turns)...", flush=True)
    scen_c = await _run_scenario(
        "C_mock_asr_mock_llm_piper",
        False,
        MockASRProvider("What is on my desk?"),
        MockTextLLMProvider(),
        tts,
        prompts_pcm[:5],
    )
    print("  C:", scen_c["ttfab_summary"], flush=True)

    await llm.aclose()
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)
    clear_moonshine_cache()
    clear_piper_voice_cache()

    report = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "peak_rss_mb": peak_rss_mb,
        },
        "scenarios": {
            "A_batch_20": scen_a,
            "B_incremental_20": scen_b,
            "C_mock_local_5": scen_c,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", OUT_PATH)


if __name__ == "__main__":
    asyncio.run(main())
