"""Phase 3.4 benchmark for local CPU Piper TTS on Apple Silicon M1."""

import asyncio
import json
from pathlib import Path
import platform
import resource
import sys
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.config import TTSConfig
from app.inference.tts import PiperTTSProvider, TTSRequest, clear_piper_voice_cache

MODEL_PATH = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
REPORT_PATH = ROOT / "reports/phase3_local_tts_benchmark.json"


async def _stream_segments(segments: list[str], delay_s: float = 0.0):
    for seg in segments:
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        yield seg


async def _measure_utterance(
    provider: PiperTTSProvider,
    turn_id: str,
    segments: list[str],
    cancel_after_first_chunk: bool = False,
) -> dict[str, object]:
    cancel_ev = asyncio.Event() if cancel_after_first_chunk else None
    t0 = time.perf_counter_ns()
    first_chunk_ns: int | None = None
    cancel_set_ns: int | None = None
    chunk_count = 0
    total_bytes = 0
    sample_rate = 22050
    channels = 1

    async for ch in provider.stream_audio(
        TTSRequest(
            session_id="bench",
            turn_id=turn_id,
            request_id=f"req-{turn_id}",
            text_stream=_stream_segments(segments),
            cancel_event=cancel_ev,
        )
    ):
        now_ns = time.perf_counter_ns()
        if not ch.is_final and ch.audio:
            if first_chunk_ns is None:
                first_chunk_ns = now_ns
            chunk_count += 1
            total_bytes += len(ch.audio)
            sample_rate = ch.sample_rate
            channels = ch.channels
            if cancel_after_first_chunk and cancel_ev is not None and not cancel_ev.is_set():
                cancel_ev.set()
                cancel_set_ns = time.perf_counter_ns()

    end_ns = time.perf_counter_ns()
    total_ms = (end_ns - t0) / 1e6
    first_chunk_ms = ((first_chunk_ns - t0) / 1e6) if first_chunk_ns is not None else None
    audio_dur_ms = (total_bytes / (sample_rate * channels * 2)) * 1000.0 if total_bytes else 0.0
    rtf = (total_ms / audio_dur_ms) if audio_dur_ms > 0 else None
    chunks_per_sec = (chunk_count / (total_ms / 1000.0)) if total_ms > 0 else 0.0
    cancel_ms = ((end_ns - cancel_set_ns) / 1e6) if cancel_set_ns is not None else None

    return {
        "turn_id": turn_id,
        "first_chunk_ms": round(first_chunk_ms, 2) if first_chunk_ms is not None else None,
        "total_synth_ms": round(total_ms, 2),
        "audio_duration_ms": round(audio_dur_ms, 2),
        "audio_bytes": total_bytes,
        "chunk_count": chunk_count,
        "chunks_per_sec": round(chunks_per_sec, 2),
        "rtf": round(rtf, 4) if rtf is not None else None,
        "cancel_latency_ms": round(cancel_ms, 2) if cancel_ms is not None else None,
    }


async def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing model at {MODEL_PATH}")

    clear_piper_voice_cache()
    tracemalloc.start()

    cfg = TTSConfig(
        provider="piper",
        piper_model_path=str(MODEL_PATH),
        piper_chunk_bytes=8192,
    )
    provider = PiperTTSProvider(cfg)

    t_init0 = time.perf_counter_ns()
    await provider._get_or_load_voice()
    init_ms = (time.perf_counter_ns() - t_init0) / 1e6

    t_warm_init0 = time.perf_counter_ns()
    await provider._get_or_load_voice()
    warm_init_ms = (time.perf_counter_ns() - t_warm_init0) / 1e6

    short_res = await _measure_utterance(
        provider, "short", ["Hello, how can I help you today?"]
    )
    long_res = await _measure_utterance(
        provider,
        "long",
        [
            "I can see a desk with a laptop, a notebook, and a coffee mug in front of you, "
            "and the room lighting looks bright enough to read the label clearly from this camera angle."
        ],
    )
    multi_sentence_res = await _measure_utterance(
        provider,
        "multi_sentence",
        [
            "Sure, let me check.",
            "I see a black keyboard on the desk.",
            "Let me know if you want more detail.",
        ],
    )
    cancel_res = await _measure_utterance(
        provider,
        "cancel",
        [
            "First clause plays briefly.",
            "Second clause should be cancelled immediately before synthesis.",
            "Third clause should never run.",
        ],
        cancel_after_first_chunk=True,
    )

    consecutive_turns = []
    for i in range(1, 6):
        consecutive_turns.append(
            await _measure_utterance(
                provider, f"turn_{i}", [f"Turn {i}: everything is running locally on CPU."]
            )
        )

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # macOS ru_maxrss is in bytes
    max_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    results = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "model": MODEL_PATH.name,
        "cold_init_ms": round(init_ms, 2),
        "warm_cache_lookup_ms": round(warm_init_ms, 4),
        "peak_rss_mb": round(max_rss_bytes / (1024 * 1024), 2),
        "tracemalloc_peak_mb": round(peak_traced_bytes / (1024 * 1024), 2),
        "short_sentence": short_res,
        "long_sentence": long_res,
        "multi_sentence": multi_sentence_res,
        "cancellation": cancel_res,
        "consecutive_turns": consecutive_turns,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
