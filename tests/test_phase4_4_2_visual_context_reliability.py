"""Phase 4.4.2 deterministic tests for visual context reliability and observability."""

import asyncio
from io import BytesIO
import logging
import sys
import time
from pathlib import Path
from typing import AsyncIterator

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.asr import MockASRProvider
from app.inference.config import InferenceConfig, ProviderConfigError
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import MockTextLLMProvider, TextLLMChunk, TextLLMProvider, TextLLMRequest
from app.inference.tts import MockTTSProvider
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import VLMChunk, VLMError, VLMProvider, VLMRequest
from app.session import AudioPacket, CompletedUtterance, SessionManager
from app.video.frame_buffer import VideoFrame


def _make_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=rgb).save(buf, format="JPEG", quality=85)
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


def _make_utterance(
    session_id: str,
    uid: int = 1,
    end_ts_us: int = 1_000_000,
) -> CompletedUtterance:
    return CompletedUtterance(
        session_id=session_id,
        utterance_id=uid,
        frames=[_make_pkt(0, end_ts_us - 32_000), _make_pkt(1, end_ts_us)],
        preroll_frames=0,
        start_timestamp_us=end_ts_us - 320_000,
        end_timestamp_us=end_ts_us,
        start_sequence=0,
        end_sequence=1,
        reason="hangover",
        incomplete=False,
    )


class _ControlledVLM(VLMProvider):
    """Deterministic mock VLM whose completion and output are controlled by asyncio events."""

    def __init__(
        self,
        *,
        gate: asyncio.Event | None = None,
        delay_s: float = 0.0,
        text: str = "A red notebook on a desk.",
        exc: Exception | None = None,
    ) -> None:
        self.gate = gate
        self.delay_s = delay_s
        self.text = text
        self.exc = exc
        self.calls = 0

    async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
        self.calls += 1
        if self.gate is not None:
            await self.gate.wait()
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.exc is not None:
            raise self.exc
        yield VLMChunk(delta=self.text, seq=0, is_final=False)
        yield VLMChunk(delta="", seq=1, is_final=True)


class _CapturingTextLLM(TextLLMProvider):
    def __init__(self) -> None:
        self.requests: list[TextLLMRequest] = []

    async def stream_response(self, request: TextLLMRequest) -> AsyncIterator[TextLLMChunk]:
        self.requests.append(request)
        yield TextLLMChunk(delta="Understood.", seq=0, is_final=False)
        yield TextLLMChunk(delta="", seq=1, is_final=True)


def test_turn_wait_timeout_config_default_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VISUAL_CONTEXT_TURN_WAIT_TIMEOUT_MS", raising=False)
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("ASR_PROVIDER", "mock")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "mock")
    cfg = InferenceConfig.from_env()
    assert cfg.visual_context_turn_wait_timeout_ms == 100
    assert cfg.to_safe_dict()["visual_context_turn_wait_timeout_ms"] == 100

    monkeypatch.setenv("VISUAL_CONTEXT_TURN_WAIT_TIMEOUT_MS", "-1")
    with pytest.raises(ProviderConfigError, match="VISUAL_CONTEXT_TURN_WAIT_TIMEOUT_MS"):
        InferenceConfig.from_env()


def test_fresh_context_returned_immediately_and_no_inflight_continues() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        session = mgr.create_session()
        vctx = VisualContextManager(max_age_us=5_000_000)

        # No cached context and no in-flight refresh -> returns immediately without waiting
        entry, is_fresh, age_ms, wait_ms = await vctx.get_or_wait_context(
            session, reference_timestamp_us=1_000_000, wait_timeout_ms=100
        )
        assert entry is None
        assert is_fresh is False
        assert age_ms is None
        assert wait_ms == 0.0

        # Fresh cached context -> returns immediately without waiting
        vctx.update_context("A blue cup.", captured_timestamp_us=900_000, frame_sequence=1)
        entry, is_fresh, age_ms, wait_ms = await vctx.get_or_wait_context(
            session, reference_timestamp_us=1_000_000, wait_timeout_ms=100
        )
        assert entry is not None and entry.description == "A blue cup."
        assert is_fresh is True
        assert age_ms == pytest.approx(100.0)
        assert wait_ms == 0.0

    asyncio.run(_run())


def test_inflight_refresh_within_timeout_is_used_and_no_duplicate_tasks() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        session = mgr.create_session()
        session.video_buffer.push(
            VideoFrame(
                sequence=1,
                timestamp_us=1_000_000,
                width=64,
                height=64,
                encoding="jpeg",
                payload=_make_jpeg((220, 40, 40)),
            )
        )
        vctx = VisualContextManager(max_age_us=5_000_000)
        vlm = _ControlledVLM(delay_s=0.025, text="A red notebook.")

        started = vctx.schedule_background_refresh(session, vlm)
        assert started is True
        await asyncio.sleep(0)
        # Duplicate call while in-flight must not launch a second refresh task
        duplicate = vctx.schedule_background_refresh(session, vlm)
        assert duplicate is False
        assert session.metrics.visual_refresh_duplicate_skipped_count == 1
        assert vlm.calls == 1

        entry, is_fresh, _, wait_ms = await vctx.get_or_wait_context(
            session, reference_timestamp_us=1_050_000, wait_timeout_ms=150
        )
        assert entry is not None and entry.description == "A red notebook."
        assert is_fresh is True
        assert 15.0 <= wait_ms <= 140.0
        assert session.metrics.visual_refresh_success_count == 1

    asyncio.run(_run())


def test_inflight_refresh_exceeding_timeout_does_not_delay_and_turn_cancel_preserves_refresh() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        session = mgr.create_session()
        session.video_buffer.push(
            VideoFrame(
                sequence=1,
                timestamp_us=1_000_000,
                width=64,
                height=64,
                encoding="jpeg",
                payload=_make_jpeg((30, 180, 50)),
            )
        )
        vctx = VisualContextManager(max_age_us=5_000_000)
        gate = asyncio.Event()
        vlm = _ControlledVLM(gate=gate, text="A green plant.")
        vctx.schedule_background_refresh(session, vlm)

        # 1. Timeout bound check (30 ms timeout while refresh is blocked on gate)
        t0 = time.perf_counter()
        entry, is_fresh, _, wait_ms = await vctx.get_or_wait_context(
            session, reference_timestamp_us=1_050_000, wait_timeout_ms=30
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert entry is None
        assert is_fresh is False
        assert elapsed_ms < 85.0
        assert wait_ms >= 20.0
        assert vctx.has_in_flight_refresh is True

        # 2. Cancelling a waiting voice turn must NOT cancel the shared background refresh
        turn_cancel = asyncio.Event()

        async def _cancel_soon() -> None:
            await asyncio.sleep(0.01)
            turn_cancel.set()

        asyncio.create_task(_cancel_soon())
        entry2, is_fresh2, _, _ = await vctx.get_or_wait_context(
            session,
            reference_timestamp_us=1_100_000,
            wait_timeout_ms=500,
            cancel_event=turn_cancel,
        )
        assert entry2 is None
        assert is_fresh2 is False
        assert vctx.has_in_flight_refresh is True

        # Release the shared refresh and confirm it still completes cleanly
        gate.set()
        if vctx._refresh_task is not None:
            await vctx._refresh_task
        assert vctx.latest is not None
        assert vctx.latest.description == "A green plant."
        await vctx.stop()

    asyncio.run(_run())


def test_background_refresh_exception_logged_and_counted_without_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _run() -> None:
        mgr = SessionManager()
        session = mgr.create_session()
        session.video_buffer.push(
            VideoFrame(
                sequence=1,
                timestamp_us=1_000_000,
                width=64,
                height=64,
                encoding="jpeg",
                payload=_make_jpeg((10, 10, 10)),
            )
        )
        vctx = VisualContextManager()
        vlm = _ControlledVLM(exc=VLMError("HTTP 429 rate limit key=SECRET_DO_NOT_LOG"))

        with caplog.at_level(logging.WARNING):
            vctx.schedule_background_refresh(session, vlm)
            await asyncio.sleep(0.03)

        assert session.metrics.visual_refresh_failure_count == 1
        assert session.metrics.visual_refresh_success_count == 0
        assert len(session.metrics.visual_refresh_duration_ns) == 1
        assert "visual_refresh_failed" in caplog.text
        assert "failure_category=rate_limit" in caplog.text
        assert "SECRET_DO_NOT_LOG" not in caplog.text

    asyncio.run(_run())


def test_stale_refresh_cannot_overwrite_newer_scene_context() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        session = mgr.create_session()
        vctx = VisualContextManager(max_age_us=5_000_000, refresh_interval_us=0)

        # Frame A (seq 1) starts refresh with generation 0
        session.video_buffer.push(
            VideoFrame(
                sequence=1,
                timestamp_us=1_000_000,
                width=64,
                height=64,
                encoding="jpeg",
                payload=_make_jpeg((240, 20, 20)),
            )
        )
        gate_a = asyncio.Event()
        vlm_a = _ControlledVLM(gate=gate_a, text="Old red scene A.")
        task_a = asyncio.create_task(
            vctx.refresh_now(
                session,
                vlm_a,
                end_timestamp_us=1_000_000,
                trigger="missing_context",
                refresh_generation=0,
            )
        )
        await asyncio.sleep(0.01)

        # Scene change advances generation to 1 and Frame B (seq 2) updates context first
        vctx.clear()  # simulates scene-change invalidation advancing generation -> 1
        session.video_buffer.push(
            VideoFrame(
                sequence=2,
                timestamp_us=2_000_000,
                width=64,
                height=64,
                encoding="jpeg",
                payload=_make_jpeg((20, 20, 240)),
            )
        )
        vlm_b = _ControlledVLM(text="New blue scene B.")
        await vctx.refresh_now(
            session,
            vlm_b,
            end_timestamp_us=2_000_000,
            trigger="scene_change",
            refresh_generation=vctx.generation,
        )
        assert vctx.latest is not None
        assert vctx.latest.description == "New blue scene B."

        # Now Frame A finishes late; it must be discarded as stale
        gate_a.set()
        res_a = await task_a
        assert res_a is None
        assert vctx.latest.description == "New blue scene B."
        assert session.metrics.visual_refresh_stale_discarded_count == 1

    asyncio.run(_run())


def test_pipeline_excludes_expired_context_and_continues_when_gemini_fails() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        session = mgr.create_session()
        session.video_buffer.push(
            VideoFrame(
                sequence=1,
                timestamp_us=100_000,
                width=64,
                height=64,
                encoding="jpeg",
                payload=_make_jpeg((200, 200, 20)),
            )
        )

        events: list[dict[str, object]] = []
        audio_chunks: list[QueuedBinaryAudio] = []
        llm = _CapturingTextLLM()
        vctx = VisualContextManager(max_age_us=500_000)  # 500 ms max age
        # Pre-seed an expired visual context (age = 1_500_000 us > 500_000 us)
        vctx.update_context("Expired yellow image.", captured_timestamp_us=100_000, frame_sequence=1)

        async def _enqueue(item: QueuedBinaryAudio, _ev: asyncio.Event, _t: float) -> bool:
            audio_chunks.append(item)
            return True

        coord = TextFirstInferenceCoordinator(
            session=session,
            asr_provider=MockASRProvider(),
            text_llm_provider=llm,
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=_ControlledVLM(exc=VLMError("Gemini down")),
            dispatch_json=lambda ev: events.append(ev),
            enqueue_binary_audio=_enqueue,
            purge_turn_audio=lambda _seq: 0,
            visual_context=vctx,
            turn_wait_timeout_ms=50,
        )
        coord.start()
        try:
            # Push a newer scene-change frame so background refresh runs and fails
            session.video_buffer.push(
                VideoFrame(
                    sequence=2,
                    timestamp_us=1_550_000,
                    width=64,
                    height=64,
                    encoding="jpeg",
                    payload=_make_jpeg((20, 200, 200)),
                )
            )
            vctx.schedule_background_refresh(session, _ControlledVLM(exc=VLMError("Gemini down")))
            await coord.handle_utterance(_make_utterance(session.session_id, uid=1, end_ts_us=1_600_000))
            for _ in range(100):
                if session.metrics.inference_turns_completed >= 1:
                    break
                await asyncio.sleep(0.01)
        finally:
            await coord.stop()

        assert len(llm.requests) == 1
        assert llm.requests[0].visual_context_text is None
        assert llm.requests[0].visual_context_is_fresh is False
        assert any(ev.get("type") == "tts_completed" for ev in events)
        assert session.metrics.visual_context_unavailable_turns == 1
        assert session.metrics.visual_refresh_failure_count == 1

    asyncio.run(_run())


def test_visual_query_receives_context_even_when_refresh_exceeds_default_100ms_bound() -> None:
    async def _run() -> None:
        class _JacketASR(MockASRProvider):
            async def transcribe_stream(self, request):
                self._transcript = "What is the color of my jacket?"
                async for ev in super().transcribe_stream(request):
                    yield ev

        mgr = SessionManager()
        session = mgr.create_session()
        session.video_buffer.push(
            VideoFrame(
                sequence=1,
                timestamp_us=1_000_000,
                width=64,
                height=64,
                encoding="jpeg",
                payload=_make_jpeg((20, 40, 200)),
            )
        )
        events: list[dict[str, object]] = []
        llm = _CapturingTextLLM()
        vlm = _ControlledVLM(delay_s=0.14, text="A person wearing a blue jacket.")
        vctx = VisualContextManager(max_age_us=5_000_000)

        async def _enqueue(item: QueuedBinaryAudio, _ev: asyncio.Event, _t: float) -> bool:
            return True

        coord = TextFirstInferenceCoordinator(
            session=session,
            asr_provider=_JacketASR(),
            text_llm_provider=llm,
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=vlm,
            dispatch_json=lambda ev: events.append(ev),
            enqueue_binary_audio=_enqueue,
            purge_turn_audio=lambda _seq: 0,
            visual_context=vctx,
            turn_wait_timeout_ms=50,
        )
        coord.start()
        try:
            vctx.schedule_background_refresh(session, vlm)
            await coord.handle_utterance(_make_utterance(session.session_id, uid=1, end_ts_us=1_100_000))
            for _ in range(100):
                if session.metrics.inference_turns_completed >= 1:
                    break
                await asyncio.sleep(0.01)
        finally:
            await coord.stop()

        assert len(llm.requests) == 1
        assert llm.requests[0].visual_context_is_fresh is True
        assert llm.requests[0].visual_context_text == "A person wearing a blue jacket."

    asyncio.run(_run())
