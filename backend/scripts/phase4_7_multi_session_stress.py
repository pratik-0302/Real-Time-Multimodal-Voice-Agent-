"""Phase 4.7 Task 1: Multi-session stress benchmark (1, 2, 5, 10 concurrent sessions).

Uses real Moonshine Tiny Streaming ASR and real Piper CPU TTS with deterministic
MockTextLLMProvider to measure local concurrency, lock contention, queue depth,
active tasks, RSS memory, failed requests, and cancellation latency without
hitting external API rate limits.
"""

from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
import resource
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.audio.packet_parser import AudioPacket  # noqa: E402
from app.inference.asr import MoonshineASRProvider  # noqa: E402
from app.inference.config import TTSConfig  # noqa: E402
from app.inference.pipeline import QueuedBinaryAudio  # noqa: E402
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator  # noqa: E402
from app.inference.text_llm import MockTextLLMProvider  # noqa: E402
from app.inference.tts import _PIPER_SYNTH_LOCK, PiperTTSProvider, TTSRequest, _synthesize_piper_pcm  # noqa: E402
from app.inference.vlm import MockVLMProvider  # noqa: E402
from app.session import CompletedUtterance, SessionManager  # noqa: E402

MAX_SAFE_RSS_MB = 1536.0


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def _make_speech_frames(tts: PiperTTSProvider, text: str = "What is on my desk right now?") -> list[np.ndarray]:
    voice = tts._voice
    pcm_bytes, src_sr, _ = _synthesize_piper_pcm(voice, text)
    samples_i16 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if src_sr != 16000 and len(samples_i16) > 0:
        target_len = max(1, int(round(len(samples_i16) * (16000.0 / src_sr))))
        x_old = np.linspace(0.0, 1.0, len(samples_i16), endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        samples_i16 = np.interp(x_new, x_old, samples_i16).astype(np.float32)
    frames: list[np.ndarray] = []
    for offset in range(0, len(samples_i16), 512):
        chunk = samples_i16[offset : offset + 512]
        if len(chunk) < 512:
            chunk = np.pad(chunk, (0, 512 - len(chunk)))
        frames.append(chunk.astype(np.float32))
    return frames


def _make_utterance(session_id: str, utt_id: int, speech_frames: list[np.ndarray]) -> CompletedUtterance:
    frames: list[AudioPacket] = []
    for i, f32 in enumerate(speech_frames):
        i16 = np.clip(f32 * 32767.0, -32768, 32767).astype(np.int16)
        frames.append(
            AudioPacket(
                sequence=i,
                timestamp_us=utt_id * 1_000_000 + i * 32_000,
                pcm_bytes=i16.tobytes(),
                samples_int16=i16,
                samples_float32=f32,
            )
        )
    return CompletedUtterance(
        session_id=session_id,
        utterance_id=utt_id,
        frames=frames,
        preroll_frames=0,
        start_timestamp_us=frames[0].timestamp_us,
        end_timestamp_us=frames[-1].timestamp_us,
        start_sequence=0,
        end_sequence=len(frames) - 1,
        reason="vad_silence",
        incomplete=False,
    )


async def _run_level(
    n_sessions: int,
    asr: MoonshineASRProvider,
    tts: PiperTTSProvider,
    speech_frames: list[np.ndarray],
) -> dict[str, object]:
    mgr = SessionManager(max_sessions=max(32, n_sessions + 4))
    sessions = [mgr.create_session() for _ in range(n_sessions)]
    events_by_sess: dict[str, list[dict[str, object]]] = {s.session_id: [] for s in sessions}
    audio_by_sess: dict[str, list[QueuedBinaryAudio]] = {s.session_id: [] for s in sessions}
    max_audio_q_depth: dict[str, int] = {s.session_id: 0 for s in sessions}
    coordinators: list[TextFirstInferenceCoordinator] = []

    for s in sessions:
        sid = s.session_id

        async def _enqueue(
            item: QueuedBinaryAudio,
            cancel_ev: asyncio.Event,
            _timeout: float,
            _sid: str = sid,
        ) -> bool:
            if cancel_ev.is_set():
                return False
            audio_by_sess[_sid].append(item)
            if len(audio_by_sess[_sid]) > max_audio_q_depth[_sid]:
                max_audio_q_depth[_sid] = len(audio_by_sess[_sid])
            return True

        coord = TextFirstInferenceCoordinator(
            session=s,
            asr_provider=asr,
            text_llm_provider=MockTextLLMProvider(delay_s=0.002),
            tts_provider=tts,
            vlm_provider=MockVLMProvider(),
            dispatch_json=events_by_sess[sid].append,
            enqueue_binary_audio=_enqueue,
            purge_turn_audio=lambda _seq: 0,
        )
        coord.start()
        coordinators.append(coord)

    t_level_start_ns = time.perf_counter_ns()
    peak_active_tasks = len(asyncio.all_tasks())

    async def _drive_session(sess_idx: int) -> dict[str, object]:
        nonlocal peak_active_tasks
        sess = sessions[sess_idx]
        coord = coordinators[sess_idx]
        utt = _make_utterance(sess.session_id, 1, speech_frames)

        # Feed incremental ASR frames with slight pacing to mimic streaming speech
        t_asr0 = time.perf_counter_ns()
        stream = asr.create_streaming_session(session_id=sess.session_id, stream_id=f"st_{sess_idx}")
        stream.start()
        for f in utt.frames:
            stream.push_pcm_float32(f.samples_float32)
            await asyncio.sleep(0.001)
            cur_tasks = len(asyncio.all_tasks())
            if cur_tasks > peak_active_tasks:
                peak_active_tasks = cur_tasks
        t_eos = time.perf_counter_ns()
        asr_res = await stream.finish()
        t_asr_done = time.perf_counter_ns()

        # Enqueue utterance into coordinator
        await sess.utterance_buffer.queue.put(utt)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            cur_tasks = len(asyncio.all_tasks())
            if cur_tasks > peak_active_tasks:
                peak_active_tasks = cur_tasks
            evs = events_by_sess[sess.session_id]
            if any(e.get("type") in ("tts_completed", "inference_error") for e in evs):
                break
            await asyncio.sleep(0.005)

        evs = events_by_sess[sess.session_id]
        failed = any(e.get("type") == "inference_error" for e in evs) or not any(
            e.get("type") == "tts_completed" for e in evs
        )
        tts_ttfb = list(sess.metrics.tts_ttfb_ns)
        tts_synth_ttfb = list(sess.metrics.tts_synthesis_ttfb_ns)
        tts_total = [
            t.get("tts_total_ms")
            for t in sess.metrics.turn_stage_traces
            if isinstance(t.get("tts_total_ms"), (int, float))
        ]
        return {
            "failed": failed,
            "asr_total_ms": round((t_asr_done - t_asr0) / 1_000_000, 2),
            "asr_finalization_ms": round((t_asr_done - t_eos) / 1_000_000, 2),
            "asr_text_len": len(asr_res.text),
            "piper_first_chunk_ms": round(tts_synth_ttfb[0] / 1_000_000, 2) if tts_synth_ttfb else None,
            "tts_queue_ttfb_ms": round(tts_ttfb[0] / 1_000_000, 2) if tts_ttfb else None,
            "piper_total_ms": round(float(tts_total[0]), 2) if tts_total else None,
            "audio_chunks": len(audio_by_sess[sess.session_id]),
        }

    results = await asyncio.gather(*[_drive_session(i) for i in range(n_sessions)])
    wall_ms = round((time.perf_counter_ns() - t_level_start_ns) / 1_000_000, 2)

    # Measure cancellation latency on session 0 with a fresh turn cancelled after first audio chunk
    s0 = sessions[0]
    c0 = coordinators[0]
    audio_before = len(audio_by_sess[s0.session_id])
    await s0.utterance_buffer.queue.put(_make_utterance(s0.session_id, 2, speech_frames))
    t_cancel_start_ns = 0
    cancel_deadline = time.monotonic() + 5.0
    while time.monotonic() < cancel_deadline:
        if len(audio_by_sess[s0.session_id]) > audio_before:
            t_cancel_start_ns = time.perf_counter_ns()
            c0.cancel_active_turn("stress_barge_in")
            break
        await asyncio.sleep(0.002)
    cancel_ack_ms = (
        round((time.perf_counter_ns() - t_cancel_start_ns) / 1_000_000, 2)
        if t_cancel_start_ns
        else None
    )
    # Wait for Piper lock release
    lock_wait_deadline = time.monotonic() + 2.0
    lock_free = False
    while time.monotonic() < lock_wait_deadline:
        if _PIPER_SYNTH_LOCK.acquire(blocking=False):
            lock_free = True
            _PIPER_SYNTH_LOCK.release()
            break
        await asyncio.sleep(0.002)
    cancel_lock_release_ms = (
        round((time.perf_counter_ns() - t_cancel_start_ns) / 1_000_000, 2)
        if t_cancel_start_ns
        else None
    )

    # Teardown
    for coord in coordinators:
        await coord.stop()
    for sess in sessions:
        mgr.delete_session(sess.session_id)
    gc.collect()

    leaked_tasks = len(
        [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
    )

    asr_totals = [float(r["asr_total_ms"]) for r in results]
    asr_finals = [float(r["asr_finalization_ms"]) for r in results]
    piper_firsts = [float(r["piper_first_chunk_ms"]) for r in results if r["piper_first_chunk_ms"] is not None]
    piper_totals = [float(r["piper_total_ms"]) for r in results if r["piper_total_ms"] is not None]
    failed_count = sum(1 for r in results if r["failed"])

    return {
        "concurrent_sessions": n_sessions,
        "wall_time_ms": wall_ms,
        "failed_requests": failed_count,
        "asr_total_ms": {"p50": _pct(asr_totals, 50), "max": max(asr_totals)},
        "asr_finalization_ms": {"p50": _pct(asr_finals, 50), "max": max(asr_finals)},
        "piper_first_chunk_ms": {
            "p50": _pct(piper_firsts, 50),
            "max": max(piper_firsts) if piper_firsts else None,
        },
        "piper_total_ms": {
            "p50": _pct(piper_totals, 50),
            "max": max(piper_totals) if piper_totals else None,
        },
        "max_audio_queue_depth": max(max_audio_q_depth.values()),
        "peak_active_tasks": peak_active_tasks,
        "leaked_tasks_after_teardown": leaked_tasks,
        "active_sessions_after_teardown": mgr.active_count,
        "rss_mb": _rss_mb(),
        "cancel_ack_ms": cancel_ack_ms,
        "cancel_lock_release_ms": cancel_lock_release_ms,
        "piper_lock_free": lock_free,
    }


async def main() -> None:
    rss_start_mb = _rss_mb()
    asr = MoonshineASRProvider(model_arch="tiny_streaming")
    await asr.prewarm()
    tts = PiperTTSProvider(
        TTSConfig(
            provider="piper",
            piper_model_path=str(ROOT / "models" / "piper" / "en_US-ljspeech-medium.onnx"),
        )
    )
    await tts.prewarm()
    rss_after_prewarm_mb = _rss_mb()
    speech_frames = _make_speech_frames(tts)

    levels: list[dict[str, object]] = []
    aborted_reason: str | None = None
    for n in (1, 2, 5, 10):
        cur_rss = _rss_mb()
        if cur_rss > MAX_SAFE_RSS_MB:
            aborted_reason = f"Aborted before {n} sessions: RSS {cur_rss} MB > {MAX_SAFE_RSS_MB} MB"
            break
        level_res = await _run_level(n, asr, tts, speech_frames)
        levels.append(level_res)

    report = {
        "phase": "4.7",
        "task": "multi_session_stress",
        "environment": {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "asr": "moonshine_tiny_streaming (real)",
            "tts": "piper_en_US-ljspeech-medium (real)",
            "text_llm": "MockTextLLMProvider (offline isolation)",
        },
        "rss_start_mb": rss_start_mb,
        "rss_after_prewarm_mb": rss_after_prewarm_mb,
        "max_safe_rss_mb": MAX_SAFE_RSS_MB,
        "aborted_reason": aborted_reason,
        "levels": levels,
    }
    out_path = ROOT / "reports" / "phase4_7_multi_session_stress.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
