"""Phase 4.4.3 deterministic tests for freshness semantics, tracing, fallback, debounce, and recovery."""

import asyncio
from io import BytesIO
import sys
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
from app.inference.text_llm import (
    MockTextLLMProvider,
    TextLLMChunk,
    TextLLMProvider,
    TextLLMRateLimitError,
    TextLLMRequest,
    TextLLMTimeoutError,
)
from app.inference.tts import MockTTSProvider, TTSAudioChunk, TTSProvider, TTSRequest, TTSError
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import VLMChunk, VLMError, VLMProvider, VLMRequest, VLMTimeoutError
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


def _make_utt(session_id: str, uid: int = 1, end_ts_us: int = 1_000_000) -> CompletedUtterance:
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


class _ScriptedASR(MockASRProvider):
    def __init__(self, text: str, delay_s: float = 0.0) -> None:
        super().__init__(transcript=text, delay_s=delay_s)


class _MockVLM(VLMProvider):
    def __init__(
        self,
        *,
        delay_s: float = 0.0,
        text: str = "A blue jacket.",
        exc: Exception | None = None,
    ) -> None:
        self.delay_s = delay_s
        self.text = text
        self.exc = exc
        self.calls = 0

    async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
        self.calls += 1
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.exc is not None:
            raise self.exc
        if self.text:
            yield VLMChunk(delta=self.text, seq=0, is_final=False)
        yield VLMChunk(delta="", seq=1, is_final=True)


class _CapturingLLM(TextLLMProvider):
    def __init__(self, exc: Exception | None = None) -> None:
        self.requests: list[TextLLMRequest] = []
        self.exc = exc

    async def stream_response(self, request: TextLLMRequest) -> AsyncIterator[TextLLMChunk]:
        self.requests.append(request)
        if self.exc is not None:
            raise self.exc
        yield TextLLMChunk(delta="Okay.", seq=0, is_final=False)
        yield TextLLMChunk(
            delta="",
            seq=1,
            is_final=True,
            timings_ms={"headers_ms": 12.0, "first_byte_ms": 13.0, "inter_token_max_ms": 1.0},
        )


class _FailingTTS(TTSProvider):
    async def stream_audio(self, request: TTSRequest) -> AsyncIterator[TTSAudioChunk]:
        if False:
            yield  # pragma: no cover
        raise TTSError("Piper synthesis failed")


def test_visual_query_max_wait_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VISUAL_QUERY_MAX_WAIT_MS", raising=False)
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("ASR_PROVIDER", "mock")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "mock")
    cfg = InferenceConfig.from_env()
    assert cfg.visual_query_max_wait_ms == 3500
    assert cfg.to_safe_dict()["visual_query_max_wait_ms"] == 3500

    monkeypatch.setenv("VISUAL_QUERY_MAX_WAIT_MS", "-5")
    with pytest.raises(ProviderConfigError, match="VISUAL_QUERY_MAX_WAIT_MS"):
        InferenceConfig.from_env()


def test_authoritative_freshness_evaluator_all_states() -> None:
    vctx = VisualContextManager(max_age_us=5_000_000)
    d_missing = vctx.evaluate_visual_freshness(reference_timestamp_us=1_000_000)
    assert (d_missing.available, d_missing.is_fresh, d_missing.reason) == (False, False, "missing")

    vctx.update_context("Red mug.", captured_timestamp_us=1_000_000, frame_sequence=1, generation=0)
    d_fresh = vctx.evaluate_visual_freshness(reference_timestamp_us=2_000_000)
    assert (d_fresh.available, d_fresh.is_fresh, d_fresh.reason) == (True, True, "fresh")
    assert d_fresh.age_ms == pytest.approx(1000.0)

    d_expired = vctx.evaluate_visual_freshness(reference_timestamp_us=6_500_000)
    assert (d_expired.available, d_expired.is_fresh, d_expired.reason) == (True, False, "expired")

    # Generation mismatch
    vctx._generation += 1  # simulate scene invalidation advancing generation
    d_gen = vctx.evaluate_visual_freshness(reference_timestamp_us=2_000_000)
    assert (d_gen.available, d_gen.is_fresh, d_gen.reason) == (True, False, "generation_mismatch")


def test_metrics_consistency_when_received_after_wait_and_when_expiring_before_llm() -> None:
    async def _run() -> None:
        # Case A: missing at turn start -> received via inflight wait -> metrics must agree (fresh_turns=1, unavailable=0)
        mgr = SessionManager()
        s1 = mgr.create_session()
        s1.video_buffer.push(
            VideoFrame(sequence=1, timestamp_us=1_000_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((10, 20, 200)))
        )
        vctx1 = VisualContextManager(max_age_us=5_000_000)
        vlm1 = _MockVLM(delay_s=0.025, text="Blue jacket.")
        llm1 = _CapturingLLM()

        async def _enq(_item: QueuedBinaryAudio, _ev: asyncio.Event, _t: float) -> bool:
            return True

        c1 = TextFirstInferenceCoordinator(
            session=s1,
            asr_provider=_ScriptedASR("What is the color of my jacket?"),
            text_llm_provider=llm1,
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=vlm1,
            dispatch_json=lambda _e: None,
            enqueue_binary_audio=_enq,
            purge_turn_audio=lambda _t: 0,
            visual_context=vctx1,
            turn_wait_timeout_ms=80,
            visual_query_max_wait_ms=500,
        )
        c1.start()
        try:
            vctx1.schedule_background_refresh(s1, vlm1)
            await c1.handle_utterance(_make_utt(s1.session_id, uid=1, end_ts_us=1_050_000))
            for _ in range(100):
                if s1.metrics.inference_turns_completed >= 1:
                    break
                await asyncio.sleep(0.01)
        finally:
            await c1.stop()

        snap1 = s1.metrics.to_dict()
        assert snap1["visual_context_freshness"]["fresh_turns"] == 1
        assert snap1["visual_context_freshness"]["unavailable_turns"] == 0
        assert snap1["visual_context_freshness"]["injected_turns"] == 1
        trace1 = snap1["turn_stage_traces"][-1]
        assert trace1["visual_context_available_at_turn_start"] is False
        assert trace1["visual_context_fresh_at_turn_start"] is False
        assert trace1["visual_context_received_after_wait"] is True
        assert trace1["visual_context_injected_into_llm"] is True
        assert trace1["visual_context_fresh_at_llm_dispatch"] is True
        assert trace1["visual_context_source"] == "inflight_refresh"
        assert "correlation_id" in trace1

        # Case B: fresh at turn start (4990 ms old), expires during 30 ms ASR before LLM dispatch
        s2 = mgr.create_session()
        vctx2 = VisualContextManager(max_age_us=5_000_000)
        vctx2.update_context("Old scene.", captured_timestamp_us=1_000_000, frame_sequence=1)
        llm2 = _CapturingLLM()
        c2 = TextFirstInferenceCoordinator(
            session=s2,
            asr_provider=_ScriptedASR("Tell me a joke.", delay_s=0.03),
            text_llm_provider=llm2,
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=_MockVLM(),
            dispatch_json=lambda _e: None,
            enqueue_binary_audio=_enq,
            purge_turn_audio=lambda _t: 0,
            visual_context=vctx2,
            turn_wait_timeout_ms=50,
            visual_query_max_wait_ms=500,
        )
        c2.start()
        try:
            await c2.handle_utterance(_make_utt(s2.session_id, uid=1, end_ts_us=5_990_000))
            for _ in range(100):
                if s2.metrics.inference_turns_completed >= 1:
                    break
                await asyncio.sleep(0.01)
        finally:
            await c2.stop()

        snap2 = s2.metrics.to_dict()
        assert snap2["visual_context_freshness"]["fresh_turns"] == 0
        assert snap2["visual_context_freshness"]["stale_turns"] == 1
        assert snap2["visual_context_freshness"]["injected_turns"] == 0
        trace2 = snap2["turn_stage_traces"][-1]
        assert trace2["visual_context_fresh_at_turn_start"] is True
        assert trace2["visual_context_fresh_at_llm_dispatch"] is False
        assert trace2["visual_context_injected_into_llm"] is False
        assert trace2["visual_context_source"] == "none"

    asyncio.run(_run())


def test_non_visual_query_never_triggers_on_demand_while_visual_query_does() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        s = mgr.create_session()
        vlm = _MockVLM(delay_s=0.01, text="Green shirt.")
        llm = _CapturingLLM()
        vctx = VisualContextManager(max_age_us=5_000_000)

        async def _enq(_item: QueuedBinaryAudio, _ev: asyncio.Event, _t: float) -> bool:
            return True

        c = TextFirstInferenceCoordinator(
            session=s,
            asr_provider=_ScriptedASR("What is two plus two?"),
            text_llm_provider=llm,
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=vlm,
            dispatch_json=lambda _e: None,
            enqueue_binary_audio=_enq,
            purge_turn_audio=lambda _t: 0,
            visual_context=vctx,
            turn_wait_timeout_ms=50,
            visual_query_max_wait_ms=500,
        )
        c.start()
        s.video_buffer.push(
            VideoFrame(sequence=1, timestamp_us=1_000_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((50, 150, 50)))
        )
        try:
            await c.handle_utterance(_make_utt(s.session_id, uid=1, end_ts_us=1_100_000))
            for _ in range(100):
                if s.metrics.inference_turns_completed >= 1:
                    break
                await asyncio.sleep(0.01)
        finally:
            await c.stop()

        assert vlm.calls == 0
        assert s.metrics.to_dict()["turn_stage_traces"][-1]["visual_context_source"] == "none"

        # Now visual query triggers bounded on_demand_refresh
        s2 = mgr.create_session()
        vlm2 = _MockVLM(delay_s=0.01, text="Green shirt.")
        c2 = TextFirstInferenceCoordinator(
            session=s2,
            asr_provider=_ScriptedASR("What am I wearing?"),
            text_llm_provider=_CapturingLLM(),
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=vlm2,
            dispatch_json=lambda _e: None,
            enqueue_binary_audio=_enq,
            purge_turn_audio=lambda _t: 0,
            visual_context=VisualContextManager(max_age_us=5_000_000),
            turn_wait_timeout_ms=50,
            visual_query_max_wait_ms=500,
        )
        c2.start()
        s2.video_buffer.push(
            VideoFrame(sequence=1, timestamp_us=1_000_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((50, 150, 50)))
        )
        try:
            await c2.handle_utterance(_make_utt(s2.session_id, uid=1, end_ts_us=1_100_000))
            for _ in range(100):
                if s2.metrics.inference_turns_completed >= 1:
                    break
                await asyncio.sleep(0.01)
        finally:
            await c2.stop()

        assert vlm2.calls == 1
        trace = s2.metrics.to_dict()["turn_stage_traces"][-1]
        assert trace["visual_context_source"] == "on_demand_refresh"
        assert trace["visual_context_injected_into_llm"] is True

    asyncio.run(_run())


def test_scene_change_debounce_and_failure_recovery() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        s = mgr.create_session()
        vctx = VisualContextManager(max_age_us=5_000_000, scene_debounce_us=300_000)
        vlm = _MockVLM(delay_s=0.0, text="Scene 1.")

        s.video_buffer.push(
            VideoFrame(sequence=1, timestamp_us=1_000_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((200, 20, 20)))
        )
        assert vctx.schedule_background_refresh(s, vlm) is True
        await asyncio.sleep(0.02)

        # Immediate second scene change within 300 ms debounce skips duplicate refresh without wiping cache
        s.video_buffer.push(
            VideoFrame(sequence=2, timestamp_us=1_050_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((20, 20, 200)))
        )
        assert vctx.schedule_background_refresh(s, vlm) is False
        assert vctx.latest is not None
        assert s.metrics.visual_refresh_duplicate_skipped_count == 1
        await vctx.stop()

        # Failure recovery: Groq rate limit, Gemini timeout, Piper error emit structured errors without crashing
        for exc, expected_code in [
            (TextLLMRateLimitError("429", retry_after_s=1.0), "rate_limit"),
            (TextLLMTimeoutError("timeout"), "timeout"),
        ]:
            s_err = mgr.create_session()
            evs: list[dict[str, object]] = []
            c_err = TextFirstInferenceCoordinator(
                session=s_err,
                asr_provider=_ScriptedASR("Hello"),
                text_llm_provider=_CapturingLLM(exc=exc),
                tts_provider=MockTTSProvider(chunk_delay_s=0.0),
                vlm_provider=_MockVLM(exc=VLMTimeoutError("gemini timeout")),
                dispatch_json=lambda e: evs.append(e),
                enqueue_binary_audio=lambda *_a: asyncio.sleep(0, result=True),
                purge_turn_audio=lambda _t: 0,
            )
            c_err.start()
            try:
                await c_err.handle_utterance(_make_utt(s_err.session_id, uid=1, end_ts_us=1_000_000))
                await asyncio.sleep(0.05)
            finally:
                await c_err.stop()
            assert any(e.get("type") == "inference_error" and e.get("error_code") == expected_code for e in evs)

        # Piper failure
        s_tts = mgr.create_session()
        evs_tts: list[dict[str, object]] = []
        c_tts = TextFirstInferenceCoordinator(
            session=s_tts,
            asr_provider=_ScriptedASR("Hello"),
            text_llm_provider=_CapturingLLM(),
            tts_provider=_FailingTTS(),
            vlm_provider=_MockVLM(),
            dispatch_json=lambda e: evs_tts.append(e),
            enqueue_binary_audio=lambda *_a: asyncio.sleep(0, result=True),
            purge_turn_audio=lambda _t: 0,
        )
        c_tts.start()
        try:
            await c_tts.handle_utterance(_make_utt(s_tts.session_id, uid=1, end_ts_us=1_000_000))
            await asyncio.sleep(0.05)
        finally:
            await c_tts.stop()
        assert any(e.get("type") == "inference_error" and e.get("stage") == "TTSError" for e in evs_tts)

    asyncio.run(_run())


def test_pending_scene_refresh_not_lost_by_debounce_and_cancelled_stop_is_clean() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        s = mgr.create_session()
        vctx = VisualContextManager(max_age_us=5_000_000, scene_debounce_us=300_000)

        class _SeqVLM(VLMProvider):
            def __init__(self) -> None:
                self.calls = 0

            async def stream_response(self, request: VLMRequest) -> AsyncIterator[VLMChunk]:
                self.calls += 1
                call_num = self.calls
                await asyncio.sleep(0.03)
                yield VLMChunk(delta=f"Scene {call_num}.", seq=0, is_final=False)
                yield VLMChunk(delta="", seq=1, is_final=True)

        vlm = _SeqVLM()
        # Frame 1 starts refresh at t=1.00s
        s.video_buffer.push(
            VideoFrame(sequence=1, timestamp_us=1_000_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((200, 10, 10)))
        )
        assert vctx.schedule_background_refresh(s, vlm) is True
        await asyncio.sleep(0.005)

        # Frame 2 (scene change at t=1.10s, < 300ms debounce) arrives while Frame 1 is in flight
        s.video_buffer.push(
            VideoFrame(sequence=2, timestamp_us=1_100_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((10, 200, 10)))
        )
        assert vctx.schedule_background_refresh(s, vlm) is False
        assert vctx._pending_scene_refresh is True

        # Wait for both Frame 1 and follow-up Frame 2 refreshes to complete
        for _ in range(50):
            if vlm.calls == 2 and not vctx.has_in_flight_refresh:
                break
            await asyncio.sleep(0.01)

        assert vlm.calls == 2
        assert vctx.latest is not None
        assert vctx.latest.description == "Scene 2."
        assert vctx._refresh_task is None

        # Verify stop() during pending scene refresh does NOT spawn a follow-up task
        s.video_buffer.push(
            VideoFrame(sequence=3, timestamp_us=2_000_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((10, 10, 200)))
        )
        assert vctx.schedule_background_refresh(s, vlm) is True
        await asyncio.sleep(0.005)
        s.video_buffer.push(
            VideoFrame(sequence=4, timestamp_us=2_100_000, width=64, height=64, encoding="jpeg", payload=_make_jpeg((200, 200, 10)))
        )
        vctx.schedule_background_refresh(s, vlm)
        assert vctx._pending_scene_refresh is True
        await vctx.stop()
        assert vctx._refresh_task is None
        assert vctx._pending_scene_refresh is False
        assert vlm.calls == 3

    asyncio.run(_run())
