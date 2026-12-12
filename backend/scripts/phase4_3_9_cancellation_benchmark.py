"""Phase 4.3.9 Task F: 20-turn controlled barge-in & cancellation benchmark."""

import argparse
import asyncio
import json
import math
from pathlib import Path
import statistics
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.asr import MockASRProvider
from app.inference.config import InferenceLimitsConfig, TTSConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import MockTextLLMProvider, TextLLMChunk, TextLLMProvider, TextLLMRequest
from app.inference.tts import MockTTSProvider, PiperTTSProvider, clear_piper_voice_cache
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider
from app.session import AudioPacket, CompletedUtterance, SessionManager

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"


def _make_pkt(seq: int, ts_us: int) -> AudioPacket:
    arr = np.full(512, 256, dtype=np.int16)
    return AudioPacket(seq, ts_us, arr.tobytes(), arr, arr.astype(np.float32) / 32768.0)


def _summarize(vals: list[float]) -> dict[str, object]:
    if not vals:
        return {"count": 0, "median_ms": None, "p95_ms": None, "max_ms": None}
    o = sorted(vals)
    n = len(o)
    return {
        "count": n,
        "median_ms": round(statistics.median(o), 2),
        "p95_ms": round(o[min(n - 1, math.ceil(0.95 * (n - 1)))], 2),
        "max_ms": round(o[-1], 2),
    }


class _SlowStreamLLM(TextLLMProvider):
    async def stream_response(self, request: TextLLMRequest):
        for i in range(6):
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            yield TextLLMChunk(delta=f"Sentence number {i + 1}. ", seq=i, is_final=False)
            await asyncio.sleep(0.04)
        yield TextLLMChunk(delta="", seq=6, is_final=True, finish_reason="stop")


async def run_cancellation_benchmark(offline: bool = True) -> dict[str, object]:
    sm = SessionManager()
    s1 = sm.create_session()
    s2 = sm.create_session()

    tts = (
        MockTTSProvider(chunk_delay_s=0.02)
        if offline
        else PiperTTSProvider(config=TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL)))
    )
    if not offline and hasattr(tts, "prewarm"):
        await tts.prewarm()

    ev1: list[dict[str, object]] = []
    ev2: list[dict[str, object]] = []
    delivered1: list[tuple[str, str]] = []
    purged_counts: list[int] = []

    async def _enq1(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
        if ce.is_set() or not s1.playback.is_turn_valid(item.turn_id):
            return False
        delivered1.append((item.turn_id, item.request_id))
        return True

    async def _enq2(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
        return not ce.is_set() and s2.playback.is_turn_valid(item.turn_id)

    def _purge1(_turn_seq: int) -> int:
        purged_counts.append(1)
        return 0

    c1 = TextFirstInferenceCoordinator(
        session=s1,
        asr_provider=MockASRProvider("Interrupt me."),
        text_llm_provider=_SlowStreamLLM(),
        tts_provider=tts,
        vlm_provider=MockVLMProvider(["Desk"]),
        dispatch_json=lambda e: ev1.append(e),
        enqueue_binary_audio=_enq1,
        purge_turn_audio=_purge1,
        limits=InferenceLimitsConfig(),
        visual_context=VisualContextManager(),
    )
    c2 = TextFirstInferenceCoordinator(
        session=s2,
        asr_provider=MockASRProvider("Healthy session."),
        text_llm_provider=MockTextLLMProvider(),
        tts_provider=MockTTSProvider(chunk_delay_s=0.0),
        vlm_provider=MockVLMProvider(["Window"]),
        dispatch_json=lambda e: ev2.append(e),
        enqueue_binary_audio=_enq2,
        purge_turn_audio=lambda _s: 0,
        limits=InferenceLimitsConfig(),
        visual_context=VisualContextManager(),
    )
    c1.start()
    c2.start()

    phases = [
        ("during_llm_generation", 0.015),
        ("during_first_sentence", 0.045),
        ("during_tts_synthesis", 0.075),
        ("during_audio_delivery", 0.110),
    ]
    cancel_ms: list[float] = []
    stale_leaks = 0

    try:
        for i in range(20):
            _phase_name, wait_s = phases[i % len(phases)]
            utt = CompletedUtterance(s1.session_id, i + 1, [_make_pkt(i, (i + 1) * 100_000)], 0, (i + 1) * 100_000, (i + 1) * 100_000 + 32_000, i, i, "hangover", False)
            await c1.handle_utterance(utt)
            await asyncio.sleep(wait_s)
            cancelled_turn_id = c1.active_turn_id
            t0 = time.perf_counter_ns()
            ok = c1.cancel_active_turn("barge_in")
            dt = round((time.perf_counter_ns() - t0) / 1e6, 3)
            if ok:
                cancel_ms.append(dt)
            before_len = len(delivered1)
            await asyncio.sleep(0.03)
            # Check no stale audio delivered after cancellation
            for tid, _rid in delivered1[before_len:]:
                if tid == cancelled_turn_id:
                    stale_leaks += 1

        # Verify history remained uncorrupted (all 20 turns were cancelled)
        history_clean = len(c1.conversation_history) == 0

        # Verify s2 completes unaffected
        u2 = CompletedUtterance(s2.session_id, 1, [_make_pkt(0, 100_000)], 0, 100_000, 132_000, 0, 0, "hangover", False)
        await c2.handle_utterance(u2)
        for _ in range(100):
            if s2.metrics.inference_turns_completed >= 1:
                break
            await asyncio.sleep(0.01)
    finally:
        await c1.stop()
        await c2.stop()
        if not offline:
            clear_piper_voice_cache()

    return {
        "mode": "offline_mock_tts" if offline else "live_piper_tts",
        "interruption_trials": 20,
        "cancelled_count": len(cancel_ms),
        "backend_cancel_ms": _summarize(cancel_ms),
        "stale_audio_after_cancel": stale_leaks,
        "history_clean_after_cancellations": history_clean,
        "other_session_completed": s2.metrics.inference_turns_completed == 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_cancellation_benchmark(offline=not args.live)), indent=2))
