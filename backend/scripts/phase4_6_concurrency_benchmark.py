"""Phase 4.6 reproducible multi-session concurrency & cancellation benchmark.

Measures real Moonshine Tiny Streaming ASR and real Piper CPU TTS across:
- Single-session baseline vs. 2-session concurrent execution
- Mid-utterance Piper cancellation and _PIPER_SYNTH_LOCK release latency
- RSS memory (macOS ru_maxrss in bytes -> MB) and leaked asyncio tasks
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import resource
import sys
import time
from typing import AsyncIterator

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.asr import MoonshineASRProvider  # noqa: E402
from app.inference.config import TTSConfig  # noqa: E402
from app.inference.tts import _PIPER_SYNTH_LOCK, PiperTTSProvider, TTSRequest  # noqa: E402


def _rss_mb() -> float:
    # On macOS, ru_maxrss is in bytes.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)


def _synthetic_speech_frames(duration_s: float = 1.0, sample_rate: int = 16000) -> list[np.ndarray]:
    frame_samples = 512
    total_frames = int((duration_s * sample_rate) / frame_samples)
    frames: list[np.ndarray] = []
    for idx in range(total_frames):
        t = (np.arange(frame_samples, dtype=np.float32) + idx * frame_samples) / sample_rate
        # Multi-harmonic tone envelope to exercise Moonshine frontend/encoder cleanly.
        sig = 0.2 * np.sin(2 * np.pi * 220.0 * t) + 0.1 * np.sin(2 * np.pi * 440.0 * t)
        frames.append(sig.astype(np.float32))
    return frames


async def _run_moonshine_session(
    asr: MoonshineASRProvider,
    session_id: str,
    frames: list[np.ndarray],
) -> dict[str, float]:
    t0 = time.perf_counter_ns()
    sess = asr.create_streaming_session(session_id=session_id, stream_id=f"{session_id}_1")
    sess.start()
    for frame in frames:
        sess.push_pcm_float32(frame)
        await asyncio.sleep(0.002)
    t_eos = time.perf_counter_ns()
    res = await sess.finish()
    t_done = time.perf_counter_ns()
    return {
        "total_ms": round((t_done - t0) / 1_000_000, 2),
        "finalization_ms": round((t_done - t_eos) / 1_000_000, 2),
        "frames_ingested": res.frames_ingested,
    }


async def _run_piper_session(
    tts: PiperTTSProvider,
    session_id: str,
    sentences: list[str],
) -> dict[str, float | int]:
    async def _text() -> AsyncIterator[str]:
        for s in sentences:
            yield s

    t0 = time.perf_counter_ns()
    first_chunk_ms: float | None = None
    chunk_count = 0
    pcm_bytes = 0
    req = TTSRequest(
        session_id=session_id,
        turn_id=f"{session_id}_turn_1",
        request_id=f"{session_id}_req_1",
        text_stream=_text(),
        cancel_event=asyncio.Event(),
    )
    async for chunk in tts.stream_audio(req):
        if not chunk.is_final and chunk.audio:
            chunk_count += 1
            pcm_bytes += len(chunk.audio)
            if first_chunk_ms is None:
                first_chunk_ms = round((time.perf_counter_ns() - t0) / 1_000_000, 2)
    total_ms = round((time.perf_counter_ns() - t0) / 1_000_000, 2)
    return {
        "first_chunk_ms": first_chunk_ms or total_ms,
        "total_ms": total_ms,
        "chunk_count": chunk_count,
        "pcm_bytes": pcm_bytes,
    }


async def _run_piper_cancel(tts: PiperTTSProvider) -> dict[str, float | int | bool]:
    async def _text() -> AsyncIterator[str]:
        yield "First sentence should complete cleanly."
        yield "Second sentence should be cancelled mid-stream before synthesis finishes."
        yield "Third sentence should never be synthesized at all."

    cancel_ev = asyncio.Event()
    chunks_before_cancel = 0
    cancel_triggered_ns = 0
    req = TTSRequest(
        session_id="cancel_sess",
        turn_id="cancel_turn_1",
        request_id="cancel_req_1",
        text_stream=_text(),
        cancel_event=cancel_ev,
    )
    async for chunk in tts.stream_audio(req):
        if not chunk.is_final and chunk.audio:
            chunks_before_cancel += 1
            if chunks_before_cancel == 1:
                cancel_triggered_ns = time.perf_counter_ns()
                cancel_ev.set()

    stream_exit_ms = round((time.perf_counter_ns() - cancel_triggered_ns) / 1_000_000, 2)
    # Measure when _PIPER_SYNTH_LOCK is confirmed released.
    lock_free = False
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if _PIPER_SYNTH_LOCK.acquire(blocking=False):
            lock_free = True
            _PIPER_SYNTH_LOCK.release()
            break
        await asyncio.sleep(0.002)
    lock_release_ms = round((time.perf_counter_ns() - cancel_triggered_ns) / 1_000_000, 2)
    return {
        "chunks_before_cancel": chunks_before_cancel,
        "stream_exit_ms": stream_exit_ms,
        "lock_release_ms": lock_release_ms,
        "lock_free": lock_free,
    }


async def main() -> None:
    rss_start_mb = _rss_mb()

    asr = MoonshineASRProvider(model_arch="tiny_streaming")
    t_asr_warm0 = time.perf_counter_ns()
    await asr.prewarm()
    asr_prewarm_ms = round((time.perf_counter_ns() - t_asr_warm0) / 1_000_000, 2)
    rss_after_asr_mb = _rss_mb()

    tts = PiperTTSProvider(
        TTSConfig(
            provider="piper",
            piper_model_path=str(ROOT / "models" / "piper" / "en_US-ljspeech-medium.onnx"),
        )
    )
    t_tts_warm0 = time.perf_counter_ns()
    await tts.prewarm()
    tts_prewarm_ms = round((time.perf_counter_ns() - t_tts_warm0) / 1_000_000, 2)
    rss_after_tts_mb = _rss_mb()

    frames = _synthetic_speech_frames(duration_s=1.0)
    asr_single = await _run_moonshine_session(asr, "asr_single", frames)
    asr_conc = await asyncio.gather(
        _run_moonshine_session(asr, "asr_conc_a", frames),
        _run_moonshine_session(asr, "asr_conc_b", frames),
    )

    sentences = [
        "Hello there, this is a concurrency test.",
        "Measuring Piper synthesis latency across sessions.",
    ]
    tts_single = await _run_piper_session(tts, "tts_single", sentences)
    tts_conc = await asyncio.gather(
        _run_piper_session(tts, "tts_conc_a", sentences),
        _run_piper_session(tts, "tts_conc_b", sentences),
    )

    piper_cancel = await _run_piper_cancel(tts)
    leaked_tasks = len([t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()])

    report = {
        "phase": "4.6",
        "environment": {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "asr_provider": "moonshine_tiny_streaming",
            "tts_provider": "piper_en_US-ljspeech-medium",
        },
        "prewarm": {
            "asr_prewarm_ms": asr_prewarm_ms,
            "tts_prewarm_ms": tts_prewarm_ms,
        },
        "memory_mb": {
            "rss_start_mb": rss_start_mb,
            "rss_after_asr_mb": rss_after_asr_mb,
            "rss_after_tts_mb": rss_after_tts_mb,
            "peak_rss_mb": _rss_mb(),
        },
        "moonshine_asr": {
            "single_session": asr_single,
            "concurrent_2_sessions": asr_conc,
        },
        "piper_tts": {
            "single_session": tts_single,
            "concurrent_2_sessions": tts_conc,
            "mid_utterance_cancel": piper_cancel,
        },
        "leaked_tasks": leaked_tasks,
    }

    out_path = ROOT / "reports" / "phase4_6_benchmarks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
