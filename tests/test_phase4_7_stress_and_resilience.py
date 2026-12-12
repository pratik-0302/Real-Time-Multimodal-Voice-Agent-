"""Phase 4.7 Tasks 3, 5, and 6: Barge-in stress, provider resilience, and resource cleanup tests."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import time
from typing import AsyncIterator

from fastapi.testclient import TestClient
import httpx
import numpy as np

from app.audio.packet_parser import AudioPacket
from app.inference.asr import ASRError, ASRProvider, ASRRequest, ASRTranscriptEvent
from app.inference.config import TTSConfig, VLMConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import (
    OpenAICompatibleTextLLMProvider,
    TextLLMChunk,
    TextLLMError,
    TextLLMProvider,
    TextLLMRateLimitError,
    TextLLMRequest,
    TextLLMTimeoutError,
)
from app.inference.tts import (
    _PIPER_SYNTH_LOCK,
    PiperTTSProvider,
    TTSAudioChunk,
    TTSError,
    TTSProvider,
    TTSRequest,
)
from app.inference.vlm import (
    GeminiVLMProvider,
    MockVLMProvider,
    VLMError,
    VLMRequest,
    VLMTimeoutError,
)
from app.main import app, session_manager
from app.session import CompletedUtterance, SessionManager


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


class _ScriptedASR(ASRProvider):
    provider_name = "scripted-asr"

    def __init__(self) -> None:
        self.raise_err: Exception | None = None
        self.text = "Hello"

    async def transcribe_stream(self, request: ASRRequest) -> AsyncIterator[ASRTranscriptEvent]:
        if self.raise_err is not None:
            err = self.raise_err
            self.raise_err = None
            raise err
        yield ASRTranscriptEvent(text=self.text, seq=0, is_final=True)


class _ScriptedLLM(TextLLMProvider):
    provider_name = "scripted-llm"

    def __init__(self) -> None:
        self.delay_before_first_s: float = 0.0
        self.sentences: list[str] = ["First sentence.", "Second sentence.", "Third sentence."]
        self.raise_err: Exception | None = None

    async def stream_response(self, request: TextLLMRequest) -> AsyncIterator[TextLLMChunk]:
        if self.delay_before_first_s > 0:
            await asyncio.sleep(self.delay_before_first_s)
        if request.cancel_event is not None and request.cancel_event.is_set():
            return
        if self.raise_err is not None:
            err = self.raise_err
            self.raise_err = None
            raise err
        for i, sent in enumerate(self.sentences):
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            await asyncio.sleep(0.01)
            yield TextLLMChunk(delta=sent + " ", seq=i, is_final=(i == len(self.sentences) - 1))


@dataclass
class _FakePiperChunk:
    audio_int16_bytes: bytes
    sample_rate: int = 22050
    sample_channels: int = 1


class _FakePiperVoice:
    def __init__(self, chunks_per_sentence: int = 3, delay_s: float = 0.015) -> None:
        self.chunks_per_sentence = chunks_per_sentence
        self.delay_s = delay_s

    def synthesize(self, _text: str):
        for _ in range(self.chunks_per_sentence):
            time.sleep(self.delay_s)
            yield _FakePiperChunk(audio_int16_bytes=b"\x01\x00" * 220)


class _FailingTTS(TTSProvider):
    provider_name = "failing-tts"

    def __init__(self) -> None:
        self.fail_next = False

    async def stream_audio(self, request: TTSRequest) -> AsyncIterator[TTSAudioChunk]:
        seq = 0
        async for _chunk in request.text_stream:
            if self.fail_next:
                self.fail_next = False
                raise TTSError("Simulated TTS failure")
            yield TTSAudioChunk(
                audio=b"\x01\x00" * 220,
                seq=seq,
                sample_rate=16000,
                channels=1,
                encoding="pcm_s16le",
                is_final=False,
            )
            seq += 1
        yield TTSAudioChunk(
            audio=b"",
            seq=seq,
            sample_rate=16000,
            channels=1,
            encoding="pcm_s16le",
            is_final=True,
        )


# ---------------------------------------------------------------------------
# Task 3: Barge-in & TTS cancellation stress (6 scenarios)
# ---------------------------------------------------------------------------


def test_barge_in_before_tts_first_sentence_later_sentences_and_immediate_new_turn() -> None:
    async def _run() -> None:
        mgr = SessionManager(max_sessions=8)
        session = mgr.create_session()
        asr = _ScriptedASR()
        llm = _ScriptedLLM()
        fake_voice = _FakePiperVoice(chunks_per_sentence=4, delay_s=0.015)
        tts = PiperTTSProvider(
            TTSConfig(provider="piper", piper_model_path="/tmp/nonexistent.onnx"),
            voice_loader=lambda *_a: fake_voice,
        )

        events: list[dict[str, object]] = []
        audio_items: list[QueuedBinaryAudio] = []
        cancelled_seqs: set[int] = set()

        async def _enqueue(item: QueuedBinaryAudio, cancel_ev: asyncio.Event, _t: float) -> bool:
            if cancel_ev.is_set() or item.turn_seq in cancelled_seqs:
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
            enqueue_binary_audio=_enqueue,
            purge_turn_audio=lambda _seq: 0,
        )
        coord.start()
        try:
            # 1. Interrupt before TTS starts (during LLM delay)
            llm.delay_before_first_s = 0.08
            await session.utterance_buffer.queue.put(_make_utterance(session.session_id, 1))
            await asyncio.sleep(0.02)
            assert coord._active_turn is not None
            cancelled_seqs.add(coord._active_turn.turn_seq)
            coord.cancel_active_turn("barge_in_before_tts")
            await asyncio.sleep(0.03)
            assert not any(a.turn_seq == 1 for a in audio_items)

            # 2. Interrupt during first sentence
            llm.delay_before_first_s = 0.0
            await session.utterance_buffer.queue.put(_make_utterance(session.session_id, 2))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not any(a.turn_seq == 2 for a in audio_items):
                await asyncio.sleep(0.005)
            cancelled_seqs.add(2)
            coord.cancel_active_turn("barge_in_first_sentence")
            await asyncio.sleep(0.03)
            assert not any(a.turn_seq == 2 and a.is_final for a in audio_items)

            # 3. Interrupt during later sentence
            await session.utterance_buffer.queue.put(_make_utterance(session.session_id, 3))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and sum(1 for a in audio_items if a.turn_seq == 3) < 2:
                await asyncio.sleep(0.005)
            cancelled_seqs.add(3)
            coord.cancel_active_turn("barge_in_later_sentence")
            await asyncio.sleep(0.03)
            assert not any(a.turn_seq == 3 and a.is_final for a in audio_items)

            # 4 & 5. Repeated interruptions followed immediately by a full turn
            for k in range(4, 7):
                await session.utterance_buffer.queue.put(_make_utterance(session.session_id, k))
                await asyncio.sleep(0.01)
                cancelled_seqs.add(k)
                coord.cancel_active_turn("rapid_barge_in")

            llm.sentences = ["Final turn succeeded."]
            ev_before = len(events)
            await session.utterance_buffer.queue.put(_make_utterance(session.session_id, 7))
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if any(e.get("type") == "tts_completed" for e in events[ev_before:]):
                    break
                await asyncio.sleep(0.01)
            assert any(e.get("type") == "tts_completed" for e in events[ev_before:])
            assert any(a.turn_seq == 7 and a.is_final for a in audio_items)

            # Piper lock must be free
            assert _PIPER_SYNTH_LOCK.acquire(blocking=False)
            _PIPER_SYNTH_LOCK.release()
        finally:
            await coord.stop()
            mgr.delete_session(session.session_id)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Task 5: Provider resilience (Groq 429/timeout/401/disconnect, Gemini timeout/SSE, ASR/TTS errors)
# ---------------------------------------------------------------------------


def test_groq_429_bounded_retries_and_no_request_storm() -> None:
    async def _run() -> None:
        calls = 0

        def _handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                status_code=429,
                headers={"retry-after": "0.01"},
                json={"error": {"message": "Rate limit exceeded"}},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        provider = OpenAICompatibleTextLLMProvider(
            base_url="https://api.groq.com/openai/v1",
            api_key="gsk_test_secret_12345",
            model="qwen/qwen3.8-27b",
            timeout_s=2.0,
            max_retries=2,
            retry_base_delay_ms=10,
            retry_max_delay_ms=20,
            client=client,
        )
        try:
            req = TextLLMRequest(
                session_id="s_429",
                turn_id="t_1",
                request_id="r_1",
                transcript="Hello",
            )
            try:
                _ = [c async for c in provider.stream_response(req)]
                assert False, "Expected TextLLMRateLimitError"
            except TextLLMRateLimitError as exc:
                assert "gsk_test_secret_12345" not in str(exc)
            # 1 initial + 2 bounded retries = 3 total calls (no request storm)
            assert calls == 3
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_groq_timeout_invalid_credentials_and_network_disconnect() -> None:
    async def _run() -> None:
        for exc_or_status, expected_cls in [
            (httpx.ReadTimeout("timed out"), TextLLMTimeoutError),
            (httpx.ConnectError("network down"), TextLLMError),
            (401, TextLLMError),
        ]:
            def _handler(
                _request: httpx.Request,
                outcome: object = exc_or_status,
            ) -> httpx.Response:
                if isinstance(outcome, Exception):
                    raise outcome
                return httpx.Response(
                    status_code=int(outcome),
                    json={"error": {"message": "Invalid API key"}},
                )

            client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
            provider = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk_secret_should_not_leak",
                model="qwen/qwen3.8-27b",
                timeout_s=1.0,
                client=client,
            )
            try:
                req = TextLLMRequest(
                    session_id="s_err",
                    turn_id="t_err",
                    request_id="r_err",
                    transcript="Hello",
                )
                try:
                    _ = [c async for c in provider.stream_response(req)]
                    assert False, f"Expected {expected_cls.__name__}"
                except expected_cls as exc:
                    assert "gsk_secret_should_not_leak" not in str(exc)
            finally:
                await client.aclose()

    asyncio.run(_run())


def test_gemini_timeout_and_malformed_sse_response() -> None:
    async def _run() -> None:
        # 1. Timeout
        def _timeout_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Gemini timeout")

        client1 = httpx.AsyncClient(transport=httpx.MockTransport(_timeout_handler))
        vlm1 = GeminiVLMProvider(
            VLMConfig(provider="gemini", gemini_api_key="AIza_secret_key_test", gemini_model="gemini-3.5-flash-lite"),
            client=client1,
        )
        try:
            req = VLMRequest(
                session_id="s_vlm",
                turn_id="t_vlm",
                request_id="r_vlm",
                pcm_audio=b"\x01\x00" * 1600,
                utterance_start_us=0,
                utterance_end_us=50_000,
                sample_rate=16000,
                channels=1,
            )
            try:
                _ = [c async for c in vlm1.stream_response(req)]
                assert False, "Expected VLMTimeoutError"
            except VLMTimeoutError as exc:
                assert "AIza_secret_key_test" not in str(exc)
        finally:
            await client1.aclose()

        # 2. Malformed SSE JSON
        def _malformed_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                status_code=200,
                headers={"content-type": "text/event-stream"},
                content=b"data: {not valid json\n\n",
            )

        client2 = httpx.AsyncClient(transport=httpx.MockTransport(_malformed_handler))
        vlm2 = GeminiVLMProvider(
            VLMConfig(provider="gemini", gemini_api_key="AIza_secret_key_test", gemini_model="gemini-3.5-flash-lite"),
            client=client2,
        )
        try:
            req = VLMRequest(
                session_id="s_vlm2",
                turn_id="t_vlm2",
                request_id="r_vlm2",
                pcm_audio=b"\x01\x00" * 1600,
                utterance_start_us=0,
                utterance_end_us=50_000,
                sample_rate=16000,
                channels=1,
            )
            try:
                _ = [c async for c in vlm2.stream_response(req)]
                assert False, "Expected VLMError"
            except VLMError as exc:
                assert "AIza_secret_key_test" not in str(exc)
        finally:
            await client2.aclose()

    asyncio.run(_run())


def test_coordinator_recovers_after_asr_llm_and_tts_failures() -> None:
    async def _run() -> None:
        mgr = SessionManager(max_sessions=8)
        session = mgr.create_session()
        asr = _ScriptedASR()
        llm = _ScriptedLLM()
        llm.sentences = ["Recovered cleanly."]
        tts = _FailingTTS()
        events: list[dict[str, object]] = []
        audio_items: list[QueuedBinaryAudio] = []

        async def _enqueue(item: QueuedBinaryAudio, cancel_ev: asyncio.Event, _t: float) -> bool:
            if cancel_ev.is_set():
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
            enqueue_binary_audio=_enqueue,
            purge_turn_audio=lambda _seq: 0,
        )
        coord.start()
        try:
            # 1. ASR failure
            asr.raise_err = ASRError("Simulated ASR failure")
            await session.utterance_buffer.queue.put(_make_utterance(session.session_id, 1))
            await asyncio.sleep(0.05)
            assert any(e.get("type") == "inference_error" for e in events)
            assert session.playback.is_playing is False

            # 2. LLM failure
            ev_n = len(events)
            llm.raise_err = TextLLMTimeoutError("Simulated LLM timeout")
            await session.utterance_buffer.queue.put(_make_utterance(session.session_id, 2))
            await asyncio.sleep(0.05)
            assert any(e.get("type") == "inference_error" for e in events[ev_n:])

            # 3. TTS failure
            ev_n = len(events)
            tts.fail_next = True
            await session.utterance_buffer.queue.put(_make_utterance(session.session_id, 3))
            await asyncio.sleep(0.05)
            assert any(e.get("type") == "inference_error" for e in events[ev_n:])

            # 4. Subsequent healthy turn must succeed completely
            ev_n = len(events)
            await session.utterance_buffer.queue.put(_make_utterance(session.session_id, 4))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if any(e.get("type") == "tts_completed" for e in events[ev_n:]):
                    break
                await asyncio.sleep(0.01)
            assert any(e.get("type") == "tts_completed" for e in events[ev_n:])
        finally:
            await coord.stop()
            mgr.delete_session(session.session_id)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Task 6: Repeated session lifecycle & cleanup validation
# ---------------------------------------------------------------------------


def test_repeated_session_websocket_cycles_clean_all_resources() -> None:
    client = TestClient(app)
    baseline_sessions = session_manager.active_count

    for i in range(5):
        create_resp = client.post("/api/session")
        assert create_resp.status_code == 201
        sid = create_resp.json()["session_id"]
        sess = session_manager.get_session(sid)
        assert sess is not None

        with client.websocket_connect(f"/ws/audio/{sid}") as audio_ws:
            with client.websocket_connect(f"/ws/video/{sid}") as _video_ws:
                sess.playback.start_turn(f"turn_cycle_{i}")
                audio_ws.send_json({"type": "playback_started", "turn_id": f"turn_cycle_{i}"})
                time.sleep(0.02)
                assert sess.playback.is_playing is True

        # After WS disconnect, playback and audio pipeline must be reset
        assert sess.playback.is_playing is False
        assert sess.audio_queue.qsize() == 0

        del_resp = client.delete(f"/api/session/{sid}")
        assert del_resp.status_code == 200
        assert session_manager.get_session(sid) is None

    assert session_manager.active_count == baseline_sessions


def test_visual_context_rate_limit_backoff_prevents_request_storm() -> None:
    async def _run() -> None:
        from io import BytesIO
        from PIL import Image
        from app.inference.visual_context import VisualContextManager
        from app.video.frame_buffer import VideoFrame

        calls = 0

        class _RateLimitedVLM(MockVLMProvider):
            async def stream_response(self, request: VLMRequest):
                nonlocal calls
                calls += 1
                raise VLMError("Gemini API error HTTP 429: quota exceeded")
                yield  # pragma: no cover

        mgr = SessionManager(max_sessions=4)
        sess = mgr.create_session()
        vctx = VisualContextManager()
        buf = BytesIO()
        Image.new("RGB", (64, 64), (200, 30, 30)).save(buf, format="JPEG")
        sess.ingest_video_frame(
            VideoFrame(
                sequence=0,
                timestamp_us=1_000_000,
                width=64,
                height=64,
                encoding="jpeg",
                payload=buf.getvalue(),
            )
        )
        vlm = _RateLimitedVLM()
        await vctx.refresh_now(sess, vlm, end_timestamp_us=1_000_000, trigger="missing_context")
        assert calls == 1
        assert sess.metrics.visual_refresh_failure_count == 1
        assert vctx.schedule_background_refresh(sess, vlm) is False
        assert calls == 1

        # Verify TextFirstInferenceCoordinator does NOT call TextLLM on a visual query when Gemini hit rate_limit
        llm = _ScriptedLLM()
        llm_called = False
        orig_stream = llm.stream_response

        async def _spy_stream(req: TextLLMRequest):
            nonlocal llm_called
            llm_called = True
            async for c in orig_stream(req):
                yield c

        llm.stream_response = _spy_stream  # type: ignore[method-assign]
        asr = _ScriptedASR()
        asr.text = "What color is my jacket?"
        tts = _FailingTTS()
        events: list[dict[str, object]] = []

        async def _enqueue(item: QueuedBinaryAudio, cancel_ev: asyncio.Event, _t: float) -> bool:
            return not cancel_ev.is_set()

        coord = TextFirstInferenceCoordinator(
            session=sess,
            asr_provider=asr,
            text_llm_provider=llm,
            tts_provider=tts,
            vlm_provider=vlm,
            dispatch_json=events.append,
            enqueue_binary_audio=_enqueue,
            purge_turn_audio=lambda _seq: 0,
            visual_context=vctx,
        )
        coord.start()
        try:
            await sess.utterance_buffer.queue.put(_make_utterance(sess.session_id, 1))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if any(e.get("type") == "tts_completed" for e in events):
                    break
                await asyncio.sleep(0.01)
            assert llm_called is False
            completed = [e for e in events if e.get("type") == "vlm_completed"]
            assert len(completed) == 1
            assert "limit has been exhausted" in str(completed[0].get("text", "")).lower()

            # Turning camera OFF disables VLM/visual context and routes visual queries to LLM-only
            coord.set_camera_enabled(False)
            assert len(sess.video_buffer.retained_entries()) == 0
            ev_before = len(events)
            await sess.utterance_buffer.queue.put(_make_utterance(sess.session_id, 2))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if any(e.get("type") == "tts_completed" for e in events[ev_before:]):
                    break
                await asyncio.sleep(0.01)
            assert any(e.get("type") == "tts_completed" for e in events[ev_before:]), f"events={events[ev_before:]}"
            assert llm_called is True

            # Turning camera back ON re-enables visual context refresh
            coord.set_camera_enabled(True)
            assert vctx._refresh_enabled is True
        finally:
            await coord.stop()

        mgr.delete_session(sess.session_id)

    asyncio.run(_run())
