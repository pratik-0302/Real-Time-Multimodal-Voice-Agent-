"""Phase 4.7 Task 2: 100-turn long-running session reliability benchmark."""

from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
import resource
import sys
import time
from typing import AsyncIterator

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.audio.packet_parser import AudioPacket  # noqa: E402
from app.inference.asr import ASRProvider, ASRRequest, ASRTranscriptEvent  # noqa: E402
from app.inference.config import TTSConfig  # noqa: E402
from app.inference.pipeline import QueuedBinaryAudio  # noqa: E402
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator  # noqa: E402
from app.inference.text_llm import (  # noqa: E402
    TextLLMChunk,
    TextLLMError,
    TextLLMProvider,
    TextLLMRequest,
)
from app.inference.tts import PiperTTSProvider, TTSError, TTSRequest  # noqa: E402
from app.inference.visual_context import VisualContextEntry, VisualContextManager  # noqa: E402
from app.inference.vlm import MockVLMProvider  # noqa: E402
from app.session import CompletedUtterance, SessionManager  # noqa: E402


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


class _ControlledASR(ASRProvider):
    provider_name = "controlled-asr"

    def __init__(self) -> None:
        self.next_text: str = "Hello"
        self.fail_next: bool = False

    async def transcribe_stream(self, request: ASRRequest) -> AsyncIterator[ASRTranscriptEvent]:
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("Injected ASR failure")
        yield ASRTranscriptEvent(text=self.next_text, seq=0, is_final=True)


class _ControlledLLM(TextLLMProvider):
    provider_name = "controlled-llm"

    def __init__(self) -> None:
        self.fail_next: bool = False
        self.saw_visual_context: list[bool] = []

    async def stream_response(self, request: TextLLMRequest) -> AsyncIterator[TextLLMChunk]:
        self.saw_visual_context.append(bool(request.visual_context_text))
        if self.fail_next:
            self.fail_next = False
            raise TextLLMError("Injected LLM failure")
        tokens = ["Sure, ", "here is ", "a concise reply."]
        for i, tok in enumerate(tokens):
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            await asyncio.sleep(0.002)
            yield TextLLMChunk(delta=tok, seq=i, is_final=(i == len(tokens) - 1))


def _make_utterance(session_id: str, utt_id: int) -> CompletedUtterance:
    f32 = np.zeros(512, dtype=np.float32)
    i16 = np.zeros(512, dtype=np.int16)
    frames = [
        AudioPacket(
            sequence=i,
            timestamp_us=utt_id * 1_000_000 + i * 32_000,
            pcm_bytes=i16.tobytes(),
            samples_int16=i16,
            samples_float32=f32,
        )
        for i in range(4)
    ]
    return CompletedUtterance(
        session_id=session_id,
        utterance_id=utt_id,
        frames=frames,
        preroll_frames=0,
        start_timestamp_us=frames[0].timestamp_us,
        end_timestamp_us=frames[-1].timestamp_us,
        start_sequence=0,
        end_sequence=3,
        reason="vad_silence",
        incomplete=False,
    )


async def main() -> None:
    rss_start_mb = _rss_mb()
    tts = PiperTTSProvider(
        TTSConfig(
            provider="piper",
            piper_model_path=str(ROOT / "models" / "piper" / "en_US-ljspeech-medium.onnx"),
        )
    )
    await tts.prewarm()
    rss_after_prewarm_mb = _rss_mb()

    mgr = SessionManager(max_sessions=8)
    session = mgr.create_session()
    asr = _ControlledASR()
    llm = _ControlledLLM()
    visual_ctx = VisualContextManager(max_age_us=5_000_000)

    events: list[dict[str, object]] = []
    audio_items: list[QueuedBinaryAudio] = []
    cancelled_turn_seqs: set[int] = set()
    stale_audio_after_cancel = 0

    async def _enqueue_audio(
        item: QueuedBinaryAudio,
        cancel_ev: asyncio.Event,
        _timeout: float,
    ) -> bool:
        nonlocal stale_audio_after_cancel
        if cancel_ev.is_set() or item.turn_seq in cancelled_turn_seqs:
            if item.turn_seq in cancelled_turn_seqs:
                stale_audio_after_cancel += 1
            return False
        audio_items.append(item)
        return True

    coord = TextFirstInferenceCoordinator(
        session=session,
        asr_provider=asr,
        text_llm_provider=llm,
        tts_provider=tts,
        vlm_provider=MockVLMProvider(),
        dispatch_json=events.append,
        enqueue_binary_audio=_enqueue_audio,
        purge_turn_audio=lambda _seq: 0,
        visual_context=visual_ctx,
    )
    coord.start()

    latencies_ms: list[float] = []
    stale_visual_injected = 0
    rss_at_50_mb: float | None = None
    expected_completed = 0
    expected_empty = 0
    expected_interrupted = 0
    expected_failed = 0

    for idx in range(100):
        turn_kind = idx % 10
        ev_start_idx = len(events)
        t0 = time.perf_counter_ns()

        if turn_kind == 2:
            # Empty ASR
            asr.next_text = ""
            expected_empty += 1
        elif turn_kind == 4:
            # Visual question with fresh context
            visual_ctx._latest = VisualContextEntry(
                description="A red mug on a wooden desk.",
                captured_timestamp_us=1_000,
                frame_sequence=idx,
                updated_at_ns=time.perf_counter_ns(),
                generation=visual_ctx._generation,
            )
            asr.next_text = "What is on my desk?"
            expected_completed += 1
        elif turn_kind == 5:
            # Visual question with EXPIRED (stale) context -> must NOT inject stale description
            visual_ctx._latest = VisualContextEntry(
                description="Old stale description",
                captured_timestamp_us=1_000,
                frame_sequence=idx,
                updated_at_ns=time.perf_counter_ns() - 15_000_000_000,  # 15s old
                generation=visual_ctx._generation,
            )
            asr.next_text = "What color is my jacket?"
            expected_completed += 1
        elif turn_kind == 6:
            # Short question
            asr.next_text = "Hi?"
            expected_completed += 1
        elif turn_kind == 7:
            # Long question
            asr.next_text = (
                "Please explain in detail how audio framing, visual context caching, "
                "and Piper synthesis work together in this voice pipeline."
            )
            expected_completed += 1
        elif turn_kind == 8:
            # Interrupted turn
            asr.next_text = "This turn will be interrupted mid-speech."
            expected_interrupted += 1
        elif turn_kind == 9 and idx % 20 == 9:
            # Provider failure every 20th turn
            asr.next_text = "Trigger provider failure"
            llm.fail_next = True
            expected_failed += 1
        else:
            # Normal / repeated question
            asr.next_text = "What is the capital of France?"
            expected_completed += 1

        llm_idx_before = len(llm.saw_visual_context)
        await session.utterance_buffer.queue.put(_make_utterance(session.session_id, idx + 1))

        if turn_kind == 8:
            await asyncio.sleep(0.015)
            if coord._active_turn is not None:
                cancelled_turn_seqs.add(coord._active_turn.turn_seq)
            coord.cancel_active_turn("barge_in")

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            new_evs = events[ev_start_idx:]
            if any(
                e.get("type") in ("tts_completed", "inference_cancelled", "inference_error", "asr_final")
                for e in new_evs
            ):
                if turn_kind == 2 and any(e.get("type") == "asr_final" for e in new_evs):
                    await asyncio.sleep(0.005)
                    break
                if turn_kind != 2 and any(
                    e.get("type") in ("tts_completed", "inference_cancelled", "inference_error")
                    for e in new_evs
                ):
                    break
            await asyncio.sleep(0.002)

        if turn_kind == 5 and len(llm.saw_visual_context) > llm_idx_before:
            if llm.saw_visual_context[-1]:
                stale_visual_injected += 1

        if turn_kind not in (2, 8) and not (turn_kind == 9 and idx % 20 == 9):
            latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000)

        # Simulate periodic session disconnect reset every 25 turns
        if idx in (24, 49, 74):
            session.reset_audio_pipeline()

        if idx == 49:
            rss_at_50_mb = _rss_mb()

    rss_at_100_mb = _rss_mb()
    max_history_len = len(coord.conversation_history)
    max_utt_q = session.utterance_buffer.queue.qsize()
    max_audio_q = session.audio_queue.qsize()

    await coord.stop()
    mgr.delete_session(session.session_id)
    gc.collect()
    rss_after_teardown_mb = _rss_mb()
    leaked_tasks = len(
        [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
    )

    report = {
        "phase": "4.7",
        "task": "100_turn_reliability",
        "total_turns": 100,
        "breakdown": {
            "normal_or_visual_or_short_long": expected_completed,
            "empty_asr": expected_empty,
            "interrupted": expected_interrupted,
            "provider_failure": expected_failed,
        },
        "completed_latency_ms": {
            "count": len(latencies_ms),
            "p50": _pct(latencies_ms, 50),
            "p90": _pct(latencies_ms, 90),
            "p95": _pct(latencies_ms, 95),
            "p99": _pct(latencies_ms, 99),
            "max": round(max(latencies_ms), 2) if latencies_ms else None,
        },
        "memory_mb": {
            "rss_start_mb": rss_start_mb,
            "rss_after_prewarm_mb": rss_after_prewarm_mb,
            "rss_at_50_turns_mb": rss_at_50_mb,
            "rss_at_100_turns_mb": rss_at_100_mb,
            "rss_after_teardown_mb": rss_after_teardown_mb,
        },
        "invariants": {
            "stale_audio_after_cancel": stale_audio_after_cancel,
            "stale_visual_injected": stale_visual_injected,
            "max_history_len": max_history_len,
            "utterance_queue_depth_end": max_utt_q,
            "audio_queue_depth_end": max_audio_q,
            "leaked_tasks": leaked_tasks,
            "active_sessions_end": mgr.active_count,
            "metrics_turns_started": session.metrics.inference_turns_started,
            "metrics_turns_completed": session.metrics.inference_turns_completed,
            "metrics_turns_cancelled": session.metrics.inference_turns_cancelled,
            "metrics_inference_errors": session.metrics.inference_errors,
        },
    }
    out_path = ROOT / "reports" / "phase4_7_100turn_reliability.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
