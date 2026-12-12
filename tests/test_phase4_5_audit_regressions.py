"""Phase 4.5 regression tests for bugs discovered during module-by-module audit."""

import asyncio
from io import BytesIO
import sys
from pathlib import Path
from typing import AsyncIterator

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.asr import ASRError, ASRProvider, ASRRequest, ASRTranscriptEvent, GeminiASRProvider, MockASRProvider, MoonshineStreamingSession
from app.inference.config import InferenceConfig, ProviderConfigError
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator, _is_visual_query
from app.inference.text_llm import (
    MockTextLLMProvider,
    TextLLMProvider,
)
from app.inference.tts import MockTTSProvider
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider, VLMChunk, VLMProvider, VLMRequest
from app.main import _app_lifespan, app, session_manager
from app.session import AudioPacket, CompletedUtterance, SessionManager
from app.video.frame_buffer import VideoFrame
from app.video.frame_signature import FrameSignatureError, compute_frame_signature


def _make_jpeg(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_pkt(seq: int = 0, ts_us: int = 100_000) -> AudioPacket:
    arr = np.full(512, 256, dtype=np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=ts_us,
        pcm_bytes=arr.tobytes(),
        samples_int16=arr,
        samples_float32=arr.astype(np.float32) / 32768.0,
    )


def _make_utt(session_id: str, uid: int = 1, ts_us: int = 1_000_000) -> CompletedUtterance:
    return CompletedUtterance(
        session_id=session_id,
        utterance_id=uid,
        frames=[_make_pkt(0, ts_us - 32_000), _make_pkt(1, ts_us)],
        preroll_frames=0,
        start_timestamp_us=ts_us - 320_000,
        end_timestamp_us=ts_us,
        start_sequence=0,
        end_sequence=1,
        reason="hangover",
        incomplete=False,
    )


def test_lifespan_shutdown_cleans_active_sessions_without_attribute_error() -> None:
    async def _run() -> None:
        s = session_manager.create_session()
        async with _app_lifespan(app):
            assert session_manager.get_session(s.session_id) is not None
        assert session_manager.get_session(s.session_id) is None

    asyncio.run(_run())


def test_compute_frame_signature_rejects_oversized_dimensions() -> None:
    huge = _make_jpeg((10, 20, 30), size=(4100, 64))
    with pytest.raises(FrameSignatureError, match="exceed allowed bounds"):
        compute_frame_signature(huge, "jpeg")


def test_moonshine_mark_end_of_speech_does_not_deadlock_when_queue_full() -> None:
    async def _run() -> None:
        class _FakeStream:
            def add_audio(self, _pcm, _sr) -> None:
                pass

            def stop(self) -> None:
                pass

            def close(self) -> None:
                pass

        class _FakeTranscriber:
            def create_stream(self, update_interval: float = 0.25):
                return _FakeStream()

        sess = MoonshineStreamingSession(
            session_id="s1",
            stream_id="st_full",
            get_transcriber=lambda: _FakeTranscriber(),
            sample_rate=16000,
        )
        # Fill queue to capacity (maxsize=512) without starting background consumer
        for _ in range(512):
            sess._queue.put_nowait(np.zeros(512, dtype=np.float32))
        assert sess._queue.full()
        sess.mark_end_of_speech()
        # Drain queue and verify EOS sentinel (None) is present
        items = []
        while not sess._queue.empty():
            items.append(sess._queue.get_nowait())
        assert items[-1] is None

    asyncio.run(_run())


def test_pending_scene_change_not_dropped_when_non_scene_frame_follows() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        s = mgr.create_session()
        vctx = VisualContextManager(
            max_age_us=5_000_000,
            refresh_interval_us=5_000_000,
            scene_debounce_us=300_000,
        )

        class _SeqVLM(VLMProvider):
            def __init__(self) -> None:
                self.calls = 0

            async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
                self.calls += 1
                n = self.calls
                await asyncio.sleep(0.03)
                yield VLMChunk(delta=f"Scene {n}.", seq=0, is_final=False)
                yield VLMChunk(delta="", seq=1, is_final=True)

        vlm = _SeqVLM()
        # Frame 1 (seq 1) starts initial refresh
        s.video_buffer.push(
            VideoFrame(sequence=1, timestamp_us=1_000_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((220, 20, 20)))
        )
        assert vctx.schedule_background_refresh(s, vlm) is True
        await asyncio.sleep(0.005)

        # Frame 2 (seq 2, scene change) arrives while Frame 1 is in flight
        s.video_buffer.push(
            VideoFrame(sequence=2, timestamp_us=1_500_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((20, 220, 20)))
        )
        assert vctx.schedule_background_refresh(s, vlm) is False
        assert vctx._pending_scene_refresh is True
        assert vctx._pending_scene_seq == 2

        # Frame 3 (seq 3, identical non-scene-change, pushed directly as retained heartbeat) arrives before Frame 1 completes
        s.video_buffer.push(
            VideoFrame(sequence=3, timestamp_us=3_200_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((20, 220, 20)))
        )

        for _ in range(60):
            if vlm.calls == 2 and not vctx.has_in_flight_refresh:
                break
            await asyncio.sleep(0.01)

        assert vlm.calls == 2
        assert vctx.latest is not None
        assert vctx.latest.description == "Scene 2."
        await vctx.stop()

    asyncio.run(_run())


def test_is_visual_query_word_boundaries() -> None:
    assert _is_visual_query("What is the weather today?") is False
    assert _is_visual_query("Can you handle this task?") is False
    assert _is_visual_query("I hate Mondays.") is False
    assert _is_visual_query("Happy holiday!") is False
    assert _is_visual_query("How many fingers am I holding up?") is True
    assert _is_visual_query("What is the color of my jacket?") is True


def test_empty_asr_transcript_resets_playback_and_counts_completed() -> None:
    async def _run() -> None:
        class _EmptyASR(ASRProvider):
            async def transcribe_stream(
                self, request: ASRRequest
            ) -> AsyncIterator[ASRTranscriptEvent]:
                yield ASRTranscriptEvent(text="   ", seq=0, is_final=True)

        mgr = SessionManager()
        s = mgr.create_session()
        c = TextFirstInferenceCoordinator(
            session=s,
            asr_provider=_EmptyASR(),
            text_llm_provider=MockTextLLMProvider(),
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=MockVLMProvider(),
            dispatch_json=lambda _e: None,
            enqueue_binary_audio=lambda *_a: asyncio.sleep(0, result=True),
            purge_turn_audio=lambda _t: 0,
        )
        c.start()
        try:
            await c.handle_utterance(_make_utt(s.session_id, uid=1, ts_us=1_000_000))
            for _ in range(50):
                if s.metrics.inference_turns_completed >= 1:
                    break
                await asyncio.sleep(0.01)
        finally:
            await c.stop()

        assert s.metrics.inference_turns_started == 1
        assert s.metrics.inference_turns_completed == 1
        assert s.playback.is_playing is False

    asyncio.run(_run())


def test_invalid_visual_wait_env_raises_provider_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("ASR_PROVIDER", "mock")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "mock")
    monkeypatch.setenv("VISUAL_QUERY_MAX_WAIT_MS", "not-an-int")
    with pytest.raises(ProviderConfigError, match="Invalid numeric inference env var"):
        InferenceConfig.from_env()
