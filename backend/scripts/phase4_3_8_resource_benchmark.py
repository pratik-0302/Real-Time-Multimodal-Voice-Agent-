"""Phase 4.3.8 resource, concurrency, queue-bound, and 50-turn memory stability benchmark."""

import asyncio
import gc
from io import BytesIO
import json
from pathlib import Path
import platform
import resource
import sys
import time
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.asr import MockASRProvider, MoonshineASRProvider, clear_moonshine_cache
from app.inference.config import InferenceLimitsConfig, TTSConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import MockTextLLMProvider
from app.inference.tts import PiperTTSProvider, clear_piper_voice_cache
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider
from app.session import AudioPacket, CompletedUtterance, SessionManager
from app.video.frame_buffer import VideoFrame

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"
OUT_PATH = ROOT / "reports/phase4_3_8_audit_results.json"


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)


def _make_pkt(seq: int, ts_us: int) -> AudioPacket:
    arr = np.full(512, 256, dtype=np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=ts_us,
        pcm_bytes=arr.tobytes(),
        samples_int16=arr,
        samples_float32=arr.astype(np.float32) / 32768.0,
    )


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (160, 120), color=rgb).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


async def main() -> None:
    clear_moonshine_cache()
    clear_piper_voice_cache()
    gc.collect()
    baseline_rss = _rss_mb()
    tasks_before = len(asyncio.all_tasks())

    asr = MoonshineASRProvider(model_arch="tiny_streaming", language="en")
    await asr.prewarm()
    rss_after_asr = _rss_mb()

    tts = PiperTTSProvider(config=TTSConfig(provider="piper", piper_model_path=str(PIPER_MODEL)))
    await tts.prewarm()
    rss_after_tts = _rss_mb()

    sm = SessionManager(max_sessions=32)
    s1 = sm.create_session()
    s2 = sm.create_session()
    rss_two_sessions = _rss_mb()

    # Run 2 concurrent sessions + 50 consecutive turns on s1 (with MockASR/MockLLM + real Piper TTS)
    ev1: list[dict[str, object]] = []
    ev2: list[dict[str, object]] = []

    async def _enq1(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
        return not ce.is_set() and s1.playback.is_turn_valid(item.turn_id)

    async def _enq2(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
        return not ce.is_set() and s2.playback.is_turn_valid(item.turn_id)

    vc1 = VisualContextManager(max_age_us=5_000_000)
    vc2 = VisualContextManager(max_age_us=5_000_000)
    c1 = TextFirstInferenceCoordinator(
        session=s1,
        asr_provider=MockASRProvider("Turn question."),
        text_llm_provider=MockTextLLMProvider(),
        tts_provider=tts,
        vlm_provider=MockVLMProvider(["Desk"]),
        dispatch_json=lambda e: ev1.append(e),
        enqueue_binary_audio=_enq1,
        purge_turn_audio=lambda _t: 0,
        limits=InferenceLimitsConfig(),
        visual_context=vc1,
    )
    c2 = TextFirstInferenceCoordinator(
        session=s2,
        asr_provider=MockASRProvider("Concurrent session question."),
        text_llm_provider=MockTextLLMProvider(),
        tts_provider=tts,
        vlm_provider=MockVLMProvider(["Window"]),
        dispatch_json=lambda e: ev2.append(e),
        enqueue_binary_audio=_enq2,
        purge_turn_audio=lambda _t: 0,
        limits=InferenceLimitsConfig(),
        visual_context=vc2,
    )
    c1.start()
    c2.start()

    # Concurrent 5 turns on both s1 and s2
    for i in range(1, 6):
        s1.video_buffer.push(VideoFrame(i, i * 1_000_000, 160, 120, "image/jpeg", _make_jpeg((10 * i, 40, 200))))
        s2.video_buffer.push(VideoFrame(i, i * 1_000_000, 160, 120, "image/jpeg", _make_jpeg((200, 20 * i, 30))))
        u1 = CompletedUtterance(s1.session_id, i, [_make_pkt(i, i * 1_000_000)], 0, i * 1_000_000, i * 1_000_000 + 32_000, i, i, "hangover", False)
        u2 = CompletedUtterance(s2.session_id, i, [_make_pkt(i, i * 1_000_000)], 0, i * 1_000_000, i * 1_000_000 + 32_000, i, i, "hangover", False)
        await asyncio.gather(c1.handle_utterance(u1), c2.handle_utterance(u2))
        for _ in range(200):
            if s1.metrics.inference_turns_completed >= i and s2.metrics.inference_turns_completed >= i:
                break
            await asyncio.sleep(0.005)

    # Continue s1 up to 50 total turns, recording RSS at 30 and 50 turns
    rss_30 = None
    for i in range(6, 51):
        u1 = CompletedUtterance(s1.session_id, i, [_make_pkt(i, i * 1_000_000)], 0, i * 1_000_000, i * 1_000_000 + 32_000, i, i, "hangover", False)
        await c1.handle_utterance(u1)
        for _ in range(200):
            if s1.metrics.inference_turns_completed >= i:
                break
            await asyncio.sleep(0.005)
        if i == 30:
            rss_30 = _rss_mb()

    rss_50 = _rss_mb()
    history_len_after_50 = len(c1.conversation_history)
    video_retained_s1 = len(s1.video_buffer)

    await c1.stop()
    await c2.stop()
    sm.delete_session(s1.session_id)
    sm.delete_session(s2.session_id)
    await asyncio.sleep(0.05)
    gc.collect()
    tasks_after_teardown = len(asyncio.all_tasks())
    rss_after_teardown = _rss_mb()

    clear_moonshine_cache()
    clear_piper_voice_cache()

    report = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "memory_mb": {
            "baseline_before_models": baseline_rss,
            "after_moonshine_prewarm": rss_after_asr,
            "after_piper_prewarm": rss_after_tts,
            "two_active_sessions": rss_two_sessions,
            "after_30_turns": rss_30,
            "after_50_turns": rss_50,
            "after_session_teardown": rss_after_teardown,
        },
        "concurrency_and_bounds": {
            "s1_turns_completed": s1.metrics.inference_turns_completed,
            "s2_turns_completed": s2.metrics.inference_turns_completed,
            "s1_history_len_bounded": history_len_after_50,
            "s1_history_max": 20,
            "s1_video_retained_len": video_retained_s1,
            "s1_video_capacity": s1.video_buffer.capacity,
            "active_sessions_after_delete": sm.active_count,
            "asyncio_tasks_before": tasks_before,
            "asyncio_tasks_after_teardown": tasks_after_teardown,
            "orphan_tasks": max(0, tasks_after_teardown - tasks_before),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
