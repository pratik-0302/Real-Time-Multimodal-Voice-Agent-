"""Phase 4.4.2 reproducible before/after benchmark for visual context coordination."""

import asyncio
from io import BytesIO
import json
from pathlib import Path
import resource
import sys
import time
from typing import AsyncIterator

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.inference.asr import MockASRProvider
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import MockTextLLMProvider
from app.inference.tts import MockTTSProvider
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import VLMChunk, VLMProvider, VLMRequest
from app.session import AudioPacket, CompletedUtterance, SessionManager
from app.video.frame_buffer import VideoFrame


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_pkt(seq: int, ts_us: int) -> AudioPacket:
    arr = np.full(512, 256, dtype=np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=ts_us,
        pcm_bytes=arr.tobytes(),
        samples_int16=arr,
        samples_float32=arr.astype(np.float32) / 32768.0,
    )


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


class _TimedVLM(VLMProvider):
    def __init__(self, delays_ms: list[float]) -> None:
        self._delays = delays_ms
        self._idx = 0

    async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
        delay = self._delays[self._idx % len(self._delays)]
        self._idx += 1
        await asyncio.sleep(delay / 1000.0)
        yield VLMChunk(delta=f"Scene {self._idx}.", seq=0, is_final=False)
        yield VLMChunk(delta="", seq=1, is_final=True)


async def _run_scenario(wait_timeout_ms: int, turns: int = 20) -> dict[str, object]:
    mgr = SessionManager()
    session = mgr.create_session()
    vctx = VisualContextManager(max_age_us=5_000_000, refresh_interval_us=0)
    # Typical mix: some refreshes finish quickly (40-75 ms), some exceed 100 ms (140 ms)
    vlm = _TimedVLM([45.0, 65.0, 55.0, 140.0, 50.0])

    ttfab_ms_list: list[float] = []
    first_chunk_ns: dict[int, int] = {}

    async def _enqueue(item: QueuedBinaryAudio, _ev: asyncio.Event, _t: float) -> bool:
        if item.turn_seq not in first_chunk_ns:
            first_chunk_ns[item.turn_seq] = time.perf_counter_ns()
        return True

    coord = TextFirstInferenceCoordinator(
        session=session,
        asr_provider=MockASRProvider(),
        text_llm_provider=MockTextLLMProvider(),
        tts_provider=MockTTSProvider(chunk_delay_s=0.0),
        vlm_provider=vlm,
        dispatch_json=lambda _ev: None,
        enqueue_binary_audio=_enqueue,
        purge_turn_audio=lambda _seq: 0,
        visual_context=vctx,
        turn_wait_timeout_ms=wait_timeout_ms,
    )
    coord.start()
    try:
        for i in range(turns):
            ts_us = (i + 1) * 1_000_000
            rgb = ((i * 53) % 255, (i * 97) % 255, (i * 131) % 255)
            session.video_buffer.push(
                VideoFrame(
                    sequence=i + 1,
                    timestamp_us=ts_us,
                    width=64,
                    height=64,
                    encoding="jpeg",
                    payload=_make_jpeg(rgb),
                )
            )
            vctx.schedule_background_refresh(session, vlm)
            # User speaks 15 ms after scene change / frame arrival
            await asyncio.sleep(0.015)
            t_start_ns = time.perf_counter_ns()
            utt = CompletedUtterance(
                session_id=session.session_id,
                utterance_id=i + 1,
                frames=[_make_pkt(i * 2, ts_us + 15_000), _make_pkt(i * 2 + 1, ts_us + 47_000)],
                preroll_frames=0,
                start_timestamp_us=ts_us + 15_000,
                end_timestamp_us=ts_us + 47_000,
                start_sequence=i * 2,
                end_sequence=i * 2 + 1,
                reason="hangover",
                incomplete=False,
            )
            await coord.handle_utterance(utt)
            while session.metrics.inference_turns_completed < i + 1:
                await asyncio.sleep(0.002)
            turn_seq = i + 1
            if turn_seq in first_chunk_ns:
                ttfab_ms_list.append((first_chunk_ns[turn_seq] - t_start_ns) / 1e6)
            await asyncio.sleep(0.02)
    finally:
        await coord.stop()

    snap = session.metrics.to_dict()
    wait_stats = snap["visual_turn_wait_ms"]
    fresh_stats = snap["visual_context_freshness"]
    fresh_pct = round(100.0 * fresh_stats["fresh_turns"] / max(1, turns), 1)
    return {
        "wait_timeout_ms": wait_timeout_ms,
        "turns": turns,
        "ttfab_p50_ms": _pct(ttfab_ms_list, 50),
        "ttfab_p95_ms": _pct(ttfab_ms_list, 95),
        "fresh_context_pct": fresh_pct,
        "fresh_turns": fresh_stats["fresh_turns"],
        "stale_turns": fresh_stats["stale_turns"],
        "unavailable_turns": fresh_stats["unavailable_turns"],
        "visual_refresh_success_count": snap["visual_refresh_success_count"],
        "visual_refresh_failure_count": snap["visual_refresh_failure_count"],
        "visual_refresh_duplicate_skipped_count": snap["visual_refresh_duplicate_skipped_count"],
        "visual_refresh_stale_discarded_count": snap["visual_refresh_stale_discarded_count"],
        "turn_wait_p50_ms": wait_stats["median_ms"],
        "turn_wait_p95_ms": wait_stats["p95_ms"],
        "turn_wait_max_ms": wait_stats["max_ms"],
    }


async def main() -> None:
    rss_before_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    before = await _run_scenario(wait_timeout_ms=0, turns=20)
    after = await _run_scenario(wait_timeout_ms=100, turns=20)
    rss_after_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    pending_tasks = len([t for t in asyncio.all_tasks() if not t.done()]) - 1
    report = {
        "before_no_wait": before,
        "after_100ms_wait": after,
        "rss_before_mb": round(rss_before_mb, 2),
        "rss_after_mb": round(rss_after_mb, 2),
        "leaked_tasks": pending_tasks,
    }
    out_path = Path(__file__).resolve().parents[2] / "reports" / "phase4_4_2_visual_context_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
