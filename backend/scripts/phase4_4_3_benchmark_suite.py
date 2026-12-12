"""Phase 4.4.3 reproducible benchmark suite: mocked scenarios A-I + separated live-provider benchmark."""

import asyncio
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import AsyncIterator

from dotenv import load_dotenv
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.inference.asr import MockASRProvider
from app.inference.config import InferenceConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import (
    OpenAICompatibleTextLLMProvider,
    TextLLMChunk,
    TextLLMProvider,
    TextLLMRequest,
)
from app.inference.tts import MockTTSProvider
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import VLMChunk, VLMProvider, VLMRequest, VLMTimeoutError
from app.main import _build_inference_providers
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


def _make_utt(session_id: str, uid: int, ts_us: int) -> CompletedUtterance:
    return CompletedUtterance(
        session_id=session_id,
        utterance_id=uid,
        frames=[_make_pkt(uid * 2, ts_us - 32_000), _make_pkt(uid * 2 + 1, ts_us)],
        preroll_frames=0,
        start_timestamp_us=ts_us - 320_000,
        end_timestamp_us=ts_us,
        start_sequence=uid * 2,
        end_sequence=uid * 2 + 1,
        reason="hangover",
        incomplete=False,
    )


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"p50": 0.0, "p95": 0.0, "max": 0.0}
    s = sorted(vals)
    n = len(s)
    return {
        "p50": round(s[int(0.50 * (n - 1))], 2),
        "p95": round(s[int(0.95 * (n - 1))], 2),
        "max": round(s[-1], 2),
    }


class _BenchVLM(VLMProvider):
    def __init__(self, delay_ms: float = 40.0, timeout: bool = False) -> None:
        self.delay_ms = delay_ms
        self.timeout = timeout

    async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
        await asyncio.sleep(self.delay_ms / 1000.0)
        if self.timeout:
            raise VLMTimeoutError("Simulated Gemini timeout")
        yield VLMChunk(delta="A person wearing a blue jacket.", seq=0, is_final=False)
        yield VLMChunk(delta="", seq=1, is_final=True)


class _BenchTextLLM(TextLLMProvider):
    def __init__(self, ttft_ms: float = 15.0) -> None:
        self.ttft_ms = ttft_ms

    async def stream_response(self, request: TextLLMRequest) -> AsyncIterator[TextLLMChunk]:
        await asyncio.sleep(self.ttft_ms / 1000.0)
        yield TextLLMChunk(delta="Your jacket is blue.", seq=0, is_final=False)
        yield TextLLMChunk(
            delta="",
            seq=1,
            is_final=True,
            timings_ms={"headers_ms": self.ttft_ms * 0.9, "first_byte_ms": self.ttft_ms, "inter_token_max_ms": 1.0},
        )


async def _run_mocked_scenario(name: str, turns: int = 10) -> dict[str, object]:
    mgr = SessionManager()
    s = mgr.create_session()
    is_visual_q = name not in ("A_audio_only", "B_camera_non_visual_warm")
    asr_text = "What is the color of my jacket?" if is_visual_q else "What is two plus two?"
    vlm = _BenchVLM(
        delay_ms=250.0 if name == "G_visual_gemini_timeout" else 45.0,
        timeout=(name == "G_visual_gemini_timeout"),
    )
    llm = _BenchTextLLM(ttft_ms=12.0)
    vctx = VisualContextManager(max_age_us=5_000_000, refresh_interval_us=2_000_000, scene_debounce_us=300_000)

    async def _enq(_item: QueuedBinaryAudio, _ev: asyncio.Event, _t: float) -> bool:
        return True

    coord = TextFirstInferenceCoordinator(
        session=s,
        asr_provider=MockASRProvider(transcript=asr_text),
        text_llm_provider=llm,
        tts_provider=MockTTSProvider(chunk_delay_s=0.0),
        vlm_provider=vlm,
        dispatch_json=lambda _e: None,
        enqueue_binary_audio=_enq,
        purge_turn_audio=lambda _t: 0,
        visual_context=vctx,
        turn_wait_timeout_ms=100,
        visual_query_max_wait_ms=150 if name == "G_visual_gemini_timeout" else 1500,
    )
    coord.start()
    try:
        for i in range(turns):
            ts_us = (i + 1) * 1_000_000
            if name in ("B_camera_non_visual_warm", "C_visual_warm", "H_consecutive_unchanged"):
                if i == 0:
                    s.video_buffer.push(VideoFrame(sequence=1, timestamp_us=ts_us - 200_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((10, 40, 200))))
                    vctx.update_context("Blue jacket.", captured_timestamp_us=ts_us - 200_000, frame_sequence=1, generation=vctx.generation)
                else:
                    # Keep entry refreshed within max_age without scene change
                    vctx.update_context("Blue jacket.", captured_timestamp_us=ts_us - 100_000, frame_sequence=1, generation=vctx.generation)
            elif name == "D_visual_missing_inflight":
                vctx.clear()
                s.video_buffer.push(VideoFrame(sequence=i + 1, timestamp_us=ts_us - 20_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg(((i * 60) % 255, 40, 200))))
                vctx.schedule_background_refresh(s, vlm)
                await asyncio.sleep(0.005)
            elif name == "E_visual_missing_no_inflight":
                vctx.clear()
                s.video_buffer.push(VideoFrame(sequence=i + 1, timestamp_us=ts_us - 20_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg(((i * 60) % 255, 80, 180))))
            elif name == "F_visual_after_scene_change":
                s.video_buffer.push(VideoFrame(sequence=i + 1, timestamp_us=ts_us - 10_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg(((i * 90) % 255, (i * 40) % 255, 100))))
                vctx.schedule_background_refresh(s, vlm)
            elif name == "G_visual_gemini_timeout":
                vctx.clear()
                s.video_buffer.push(VideoFrame(sequence=i + 1, timestamp_us=ts_us - 20_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg(((i * 50) % 255, 20, 20))))
                vctx.schedule_background_refresh(s, vlm)
            elif name == "I_rapid_scene_changes":
                for sub in range(3):
                    s.video_buffer.push(VideoFrame(sequence=i * 3 + sub + 1, timestamp_us=ts_us - (3 - sub) * 20_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg(((i * 70 + sub * 80) % 255, 30, 200))))
                    vctx.schedule_background_refresh(s, vlm)
                    await asyncio.sleep(0.01)

            await coord.handle_utterance(_make_utt(s.session_id, i + 1, ts_us))
            while s.metrics.inference_turns_completed < i + 1:
                await asyncio.sleep(0.005)
    finally:
        await coord.stop()

    snap = s.metrics.to_dict()
    traces = snap["turn_stage_traces"]
    fresh_pct = round(100.0 * snap["visual_context_freshness"]["fresh_turns"] / turns, 1)
    injected_pct = round(100.0 * snap["visual_context_freshness"]["injected_turns"] / turns, 1)
    return {
        "scenario": name,
        "turns": turns,
        "completed": snap["inference_turns_completed"],
        "errors": snap["inference_errors"],
        "fresh_context_pct": fresh_pct,
        "injected_pct": injected_pct,
        "visual_wait_ms": _stats([float(t["visual_turn_wait_ms"]) for t in traces]),
        "groq_ttft_ms": _stats([float(t["groq_ttft_ms"]) for t in traces]),
        "tts_ttfb_ms": _stats([float(t["tts_ttfb_ms"]) for t in traces if t.get("tts_ttfb_ms") is not None]),
        "first_audio_enqueue_ms": _stats([float(t["first_audio_enqueue_ms"]) for t in traces]),
        "refresh_success": snap["visual_refresh_success_count"],
        "refresh_failure": snap["visual_refresh_failure_count"],
        "duplicate_skipped": snap["visual_refresh_duplicate_skipped_count"],
    }


async def _run_live_benchmark() -> dict[str, object]:
    load_dotenv("/Users/partiksuryavanshi/Documents/realtime-voice-agent/.env")
    vlm, tts, cfg = _build_inference_providers()
    if not cfg.text_llm_api_key.strip() or not cfg.vlm.gemini_api_key.strip():
        return {"skipped": True, "reason": "Missing API keys"}

    llm = OpenAICompatibleTextLLMProvider(
        base_url=cfg.text_llm_base_url,
        api_key=cfg.text_llm_api_key,
        model=cfg.text_llm_model,
        timeout_s=cfg.text_llm_timeout_s,
        max_tokens=64,
    )
    if hasattr(tts, "prewarm"):
        tts.prewarm()

    mgr = SessionManager()
    s = mgr.create_session()
    vctx = VisualContextManager(
        max_age_us=cfg.visual_context_max_age_ms * 1000,
        refresh_interval_us=cfg.visual_context_refresh_interval_ms * 1000,
    )
    # Seed initial scene with real Gemini refresh once
    s.video_buffer.push(VideoFrame(sequence=1, timestamp_us=1_000_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((20, 60, 220))))
    await vctx.refresh_now(s, vlm, end_timestamp_us=1_000_000, trigger="missing_context")

    prompts = [
        ("non_visual", "What is the capital of Japan?"),
        ("cached_visual", "What color is my jacket?"),
        ("non_visual", "Name three planets."),
        ("cached_visual", "What am I wearing?"),
        ("non_visual", "What is five times six?"),
    ] * 2  # 10 live turns (respects Groq 30 RPM free-tier limit cleanly)

    class _RotatingASR(MockASRProvider):
        def __init__(self) -> None:
            super().__init__()
            self._idx = 0
        async def transcribe_stream(self, request):
            self._transcript = prompts[self._idx][1]
            self._idx += 1
            async for ev in super().transcribe_stream(request):
                yield ev

    async def _enq(_item: QueuedBinaryAudio, _ev: asyncio.Event, _t: float) -> bool:
        return True

    coord = TextFirstInferenceCoordinator(
        session=s,
        asr_provider=_RotatingASR(),
        text_llm_provider=llm,
        tts_provider=tts,
        vlm_provider=vlm,
        dispatch_json=lambda _e: None,
        enqueue_binary_audio=_enq,
        purge_turn_audio=lambda _t: 0,
        visual_context=vctx,
        turn_wait_timeout_ms=cfg.visual_context_turn_wait_timeout_ms,
        visual_query_max_wait_ms=cfg.visual_query_max_wait_ms,
    )
    coord.start()
    try:
        for i, (kind, _) in enumerate(prompts):
            ts_us = (i + 2) * 1_000_000
            if vctx.latest is not None:
                vctx.update_context(vctx.latest.description, captured_timestamp_us=ts_us - 200_000, frame_sequence=1, generation=vctx.generation)
            await coord.handle_utterance(_make_utt(s.session_id, i + 1, ts_us))
            while s.metrics.inference_turns_completed + s.metrics.inference_errors < i + 1:
                await asyncio.sleep(0.01)
            await asyncio.sleep(1.2)
    finally:
        await coord.stop()

    snap = s.metrics.to_dict()
    traces = snap["turn_stage_traces"]
    return {
        "skipped": False,
        "text_llm_model": cfg.text_llm_model,
        "gemini_model": cfg.vlm.gemini_model,
        "turns": len(prompts),
        "completed": snap["inference_turns_completed"],
        "errors": snap["inference_errors"],
        "fresh_turns": snap["visual_context_freshness"]["fresh_turns"],
        "injected_turns": snap["visual_context_freshness"]["injected_turns"],
        "gemini_refresh_ms": snap["visual_refresh_duration_ms"],
        "visual_wait_ms": _stats([float(t["visual_turn_wait_ms"]) for t in traces]),
        "groq_ttft_ms": _stats([float(t["groq_ttft_ms"]) for t in traces]),
        "piper_ttfb_ms": _stats([float(t["tts_ttfb_ms"]) for t in traces if t.get("tts_ttfb_ms") is not None]),
        "first_audio_enqueue_ms": _stats([float(t["first_audio_enqueue_ms"]) for t in traces]),
    }


async def main() -> None:
    rss_start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    scenarios = [
        "A_audio_only",
        "B_camera_non_visual_warm",
        "C_visual_warm",
        "D_visual_missing_inflight",
        "E_visual_missing_no_inflight",
        "F_visual_after_scene_change",
        "G_visual_gemini_timeout",
        "H_consecutive_unchanged",
        "I_rapid_scene_changes",
    ]
    mocked = [await _run_mocked_scenario(sc, turns=10) for sc in scenarios]
    live = await _run_live_benchmark()
    rss_end = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    leaked = len([t for t in asyncio.all_tasks() if not t.done()]) - 1
    out = {
        "mocked_scenarios": mocked,
        "live_benchmark": live,
        "rss_start_mb": round(rss_start, 2),
        "rss_end_mb": round(rss_end, 2),
        "leaked_tasks": leaked,
    }
    out_path = Path(__file__).resolve().parents[2] / "reports" / "phase4_4_3_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
