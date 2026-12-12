"""Phase 4.3.3 Groq LLM + Moonshine ASR + Piper TTS pipeline benchmark."""

import asyncio
from contextlib import suppress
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
from piper_tts import PiperVoice

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / ".env", override=True)

from app.inference.asr import ASRRequest, MoonshineASRProvider, clear_moonshine_cache
from app.inference.config import InferenceConfig, InferenceLimitsConfig, TTSConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import (
    OpenAICompatibleTextLLMProvider,
    TextLLMError,
    TextLLMRateLimitError,
    TextLLMRequest,
    TextLLMTimeoutError,
)
from app.inference.tts import PiperTTSProvider, clear_piper_voice_cache
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider
from app.session import AudioPacket, CompletedUtterance, SessionManager

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase4_3_3_groq_benchmarks.json"

TEST_PROMPTS = [
    ("Turn on the desk lamp.", "A wooden desk with a silver laptop, a ceramic mug, and a black desk lamp."),
    ("What is next to the laptop?", "A wooden desk with a silver laptop, a ceramic mug, and a black desk lamp."),
    ("Tell me a short fun fact about space.", "A person sitting in a home office."),
    ("How many objects are on the table?", "A dining table with two plates, a water bottle, and a red notebook."),
    ("What color is the notebook on the table?", "A dining table with two plates, a water bottle, and a red notebook."),
    ("Give me one tip to stay focused while studying.", "A person sitting at a desk with an open book."),
    ("Is the room well lit right now?", "A brightly lit living room with a green plant near the window."),
    ("What kind of plant is near the window?", "A brightly lit living room with a green plant near the window."),
    ("Remind me what I asked about the notebook earlier.", "A dining table with two plates, a water bottle, and a red notebook."),
    ("Summarize what you see in one brief sentence.", "A silver laptop, a ceramic mug, and a black desk lamp on a wooden desk."),
    ("Say goodbye briefly.", "A person waving at the webcam."),
]


def _synth_16k_pcm16(voice: PiperVoice, text: str) -> bytes:
    pcm22k = b"".join(c.audio_int16_bytes for c in voice.synthesize(text))
    f22k = np.frombuffer(pcm22k, dtype="<i2").astype(np.float32) / 32768.0
    n16k = max(1, int(len(f22k) * 16000 / 22050))
    f16k = np.interp(np.linspace(0, len(f22k) - 1, n16k), np.arange(len(f22k)), f22k)
    return (np.clip(f16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _packets_from_pcm(pcm16: bytes, start_ts_us: int = 1_000_000) -> tuple[list[AudioPacket], int]:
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


async def _measure_standalone_llm(
    llm: OpenAICompatibleTextLLMProvider,
    prompt_text: str,
    visual_text: str,
    turn_idx: int,
) -> dict[str, object]:
    req = TextLLMRequest(
        session_id="bench_llm",
        turn_id=f"llm_{turn_idx}",
        request_id=f"req_{turn_idx}",
        transcript=prompt_text,
        visual_context_text=visual_text,
        visual_context_is_fresh=True,
        visual_context_age_ms=150.0,
    )
    t0 = time.perf_counter_ns()
    ttft_ms: float | None = None
    first_sentence_ms: float | None = None
    accum: list[str] = []
    in_tok: int | None = None
    out_tok: int | None = None
    finish_reason: str | None = None
    async for chunk in llm.stream_response(req):
        now_ms = (time.perf_counter_ns() - t0) / 1e6
        if not chunk.is_final and chunk.delta:
            if ttft_ms is None:
                ttft_ms = now_ms
            accum.append(chunk.delta)
            joined = "".join(accum)
            if first_sentence_ms is None and any(p in joined for p in (".", "!", "?")):
                first_sentence_ms = now_ms
        if chunk.is_final:
            finish_reason = chunk.finish_reason
            in_tok = chunk.input_tokens
            out_tok = chunk.output_tokens
    total_ms = (time.perf_counter_ns() - t0) / 1e6
    if first_sentence_ms is None:
        first_sentence_ms = total_ms
    tps = (
        round(out_tok / (total_ms / 1000.0), 2)
        if out_tok is not None and total_ms > 0
        else None
    )
    return {
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "first_sentence_ms": round(first_sentence_ms, 2),
        "total_ms": round(total_ms, 2),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "tokens_per_sec": tps,
        "finish_reason": finish_reason,
        "response_text": "".join(accum).strip(),
    }


async def _bench_model(
    model_id: str,
    base_url: str,
    api_key: str,
    timeout_s: float,
    max_tokens: int,
    asr: MoonshineASRProvider,
    tts: PiperTTSProvider,
    pre_pcm: list[tuple[str, str, bytes]],
) -> dict[str, object]:
    sm = SessionManager()
    session = sm.create_session()
    llm = OpenAICompatibleTextLLMProvider(
        base_url=base_url,
        api_key=api_key,
        model=model_id,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
    )
    vcm = VisualContextManager(max_age_us=10_000_000)

    # Standalone LLM cold vs warm connection probe (2 turns: cold + warm)
    standalone_cold = await _measure_standalone_llm(llm, pre_pcm[0][0], pre_pcm[0][1], 0)
    standalone_warm = await _measure_standalone_llm(llm, pre_pcm[1][0], pre_pcm[1][1], 1)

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
        asr_provider=asr,
        text_llm_provider=llm,
        tts_provider=tts,
        vlm_provider=MockVLMProvider(["unused"]),
        dispatch_json=lambda ev: events.append(ev),
        enqueue_binary_audio=_enq,
        purge_turn_audio=lambda _seq: 0,
        limits=InferenceLimitsConfig(),
        visual_context=vcm,
    )
    coord.start()

    turns_out: list[dict[str, object]] = []
    rate_limit_errors = 0
    timeout_errors = 0
    other_errors = 0

    try:
        for idx, (prompt_txt, visual_txt, pcm16) in enumerate(pre_pcm, start=1):
            pkts, end_ts = _packets_from_pcm(pcm16, start_ts_us=idx * 10_000_000)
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
            ev_start_idx = len(events)
            turn_id = f"turn_{idx:03d}"
            await coord.handle_utterance(utt)

            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                turn_evs = events[ev_start_idx:]
                if turn_id in last_audio_ns or any(
                    e.get("type") == "inference_error" for e in turn_evs
                ):
                    break
                await asyncio.sleep(0.01)

            turn_evs = events[ev_start_idx:]
            err_ev = next((e for e in turn_evs if e.get("type") == "inference_error"), None)
            if err_ev is not None:
                msg = str(err_ev.get("error", ""))
                if "429" in msg or "RateLimit" in msg:
                    rate_limit_errors += 1
                elif "Timeout" in msg or "timed out" in msg.lower():
                    timeout_errors += 1
                else:
                    other_errors += 1
                turns_out.append({"turn": idx, "prompt": prompt_txt, "ok": False, "error": msg})
                continue

            started = next((e for e in turn_evs if e.get("type") == "inference_started"), {})
            asr_first = next((e for e in turn_evs if e.get("type") == "asr_partial"), None)
            asr_final = next((e for e in turn_evs if e.get("type") == "asr_final"), {})
            vlm_deltas = [e for e in turn_evs if e.get("type") == "vlm_text_delta"]
            vlm_done = next((e for e in turn_evs if e.get("type") == "vlm_completed"), {})
            tts_started = next((e for e in turn_evs if e.get("type") == "tts_started"), {})

            t0 = utt.completed_at_ns
            audio_dur_ms = (len(pcm16) / 2.0) / 16000.0 * 1000.0
            asr_first_ms = (
                round((int(asr_first["server_ns"]) - t0) / 1e6, 2) if asr_first else None
            )
            asr_final_ms = (
                round((int(asr_final["server_ns"]) - t0) / 1e6, 2)
                if "server_ns" in asr_final
                else None
            )
            asr_rtf = (
                round(asr_final_ms / audio_dur_ms, 4)
                if asr_final_ms is not None and audio_dur_ms > 0
                else None
            )
            llm_start_ns = int(asr_final.get("server_ns", t0))
            llm_ttft_ms = (
                round((int(vlm_deltas[0]["server_ns"]) - llm_start_ns) / 1e6, 2)
                if vlm_deltas
                else None
            )
            llm_total_ms = (
                round((int(vlm_done["server_ns"]) - llm_start_ns) / 1e6, 2)
                if "server_ns" in vlm_done
                else None
            )
            tts_start_ns = int(tts_started.get("server_ns", llm_start_ns))
            tts_ttfb_ms = (
                round((first_audio_ns[turn_id] - tts_start_ns) / 1e6, 2)
                if turn_id in first_audio_ns
                else None
            )
            tts_total_ms = (
                round((last_audio_ns[turn_id] - tts_start_ns) / 1e6, 2)
                if turn_id in last_audio_ns
                else None
            )
            ttfab_ms = (
                round((first_audio_ns[turn_id] - t0) / 1e6, 2)
                if turn_id in first_audio_ns
                else None
            )
            turns_out.append(
                {
                    "turn": idx,
                    "ok": True,
                    "prompt": prompt_txt,
                    "transcript": asr_final.get("text", ""),
                    "response": vlm_done.get("text", ""),
                    "audio_dur_ms": round(audio_dur_ms, 1),
                    "asr_first_partial_ms": asr_first_ms,
                    "asr_final_ms": asr_final_ms,
                    "asr_rtf": asr_rtf,
                    "llm_ttft_ms": llm_ttft_ms,
                    "llm_total_ms": llm_total_ms,
                    "tts_ttfb_ms": tts_ttfb_ms,
                    "tts_total_ms": tts_total_ms,
                    "ttfab_ms": ttfab_ms,
                }
            )
            await asyncio.sleep(0.2)

        # Barge-in cancellation latency check
        pkts_b, end_b = _packets_from_pcm(pre_pcm[2][2], start_ts_us=999_000_000)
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
        await llm.aclose()

    ok_turns = [t for t in turns_out if t["ok"]]
    warm_turns = ok_turns[1:] if len(ok_turns) > 1 else ok_turns
    return {
        "model_id": model_id,
        "standalone_llm_cold": standalone_cold,
        "standalone_llm_warm": standalone_warm,
        "turns_attempted": len(pre_pcm),
        "turns_succeeded": len(ok_turns),
        "rate_limit_errors": rate_limit_errors,
        "timeout_errors": timeout_errors,
        "other_errors": other_errors,
        "barge_in_cancelled": cancelled,
        "barge_in_cancel_latency_ms": cancel_ms,
        "cold_ttfab_ms": ok_turns[0]["ttfab_ms"] if ok_turns else None,
        "warm_ttfab_summary": _summarize([float(t["ttfab_ms"]) for t in warm_turns if t["ttfab_ms"] is not None]),
        "warm_llm_ttft_summary": _summarize([float(t["llm_ttft_ms"]) for t in warm_turns if t["llm_ttft_ms"] is not None]),
        "warm_llm_total_summary": _summarize([float(t["llm_total_ms"]) for t in warm_turns if t["llm_total_ms"] is not None]),
        "warm_asr_final_summary": _summarize([float(t["asr_final_ms"]) for t in warm_turns if t["asr_final_ms"] is not None]),
        "warm_tts_ttfb_summary": _summarize([float(t["tts_ttfb_ms"]) for t in warm_turns if t["tts_ttfb_ms"] is not None]),
        "turns": turns_out,
    }


async def main() -> None:
    cfg = InferenceConfig.from_env()
    api_key = cfg.text_llm_api_key
    if not api_key:
        raise RuntimeError("GROQ_API_KEY / TEXT_LLM_API_KEY is required")

    voice = PiperVoice.load(str(PIPER_MODEL))
    pre_pcm = [(p, v, _synth_16k_pcm16(voice, p)) for p, v in TEST_PROMPTS]

    asr = MoonshineASRProvider(
        model_path=cfg.moonshine_model_path,
        model_arch=cfg.moonshine_model_arch,
        language=cfg.asr_language,
    )
    tts = PiperTTSProvider(
        config=TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL)),
        limits=cfg.limits,
    )

    # Warm up Moonshine and Piper once before model benchmarks
    _ = [e async for e in asr.transcribe_stream(ASRRequest("w", "w", "w", pre_pcm[0][2]))]
    from app.inference.tts import TTSRequest

    _ = [c async for c in tts.stream_audio(TTSRequest("w", "w", "w", "Ready."))]

    models_to_test = [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
    ]
    results = []
    for mid in models_to_test:
        print(f"Benchmarking {mid} ({len(pre_pcm)} turns)...", flush=True)
        res = await _bench_model(
            model_id=mid,
            base_url=cfg.text_llm_base_url or "https://api.groq.com/openai/v1",
            api_key=api_key,
            timeout_s=cfg.text_llm_timeout_s,
            max_tokens=cfg.text_llm_max_tokens,
            asr=asr,
            tts=tts,
            pre_pcm=pre_pcm,
        )
        results.append(res)
        print(
            f"  -> {mid}: ok={res['turns_succeeded']}/{res['turns_attempted']} "
            f"warm_ttfab_median={res['warm_ttfab_summary']['median_ms']}ms "
            f"warm_llm_ttft_median={res['warm_llm_ttft_summary']['median_ms']}ms",
            flush=True,
        )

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
        "baselines_historical": {
            "A_persistent_gemini_vlm_piper_testclient_warm_ms": 1521.94,
            "A_persistent_gemini_vlm_piper_chrome157_warm_ms": 4176.55,
            "B_gemini_asr_gemini_llm_piper_warm_ms": 5166.73,
            "C_moonshine_asr_gemini_llm_piper_warm_ms": 3557.77,
        },
        "models": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
