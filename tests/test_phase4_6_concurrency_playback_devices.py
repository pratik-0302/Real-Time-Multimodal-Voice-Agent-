"""Phase 4.6 regression tests: inference concurrency, Piper cancellation, and playback lifecycle."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import AsyncIterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio.packet_parser import AudioPacket
from app.inference.asr import (
    ASRProvider,
    ASRRequest,
    ASRTranscriptEvent,
    MoonshineStreamingSession,
)
from app.inference.config import TTSConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import TextLLMChunk, TextLLMProvider, TextLLMRequest
from app.inference.tts import (
    _PIPER_SYNTH_LOCK,
    PiperTTSProvider,
    TTSAudioChunk,
    TTSProvider,
    TTSRequest,
    _synthesize_piper_pcm,
)
from app.inference.vlm import MockVLMProvider
from app.main import app, session_manager
from app.playback.playback_state import PlaybackStateManager
from app.session import CompletedUtterance, SessionManager


# ---------------------------------------------------------------------------
# Helpers for deterministic concurrency & Piper cancellation tests
# ---------------------------------------------------------------------------


@dataclass
class _FakePiperAudioChunk:
    audio_int16_bytes: bytes
    sample_rate: int = 22050
    sample_channels: int = 1


class _FakePiperVoice:
    def __init__(self, chunk_count: int = 5, per_chunk_delay_s: float = 0.03) -> None:
        self.chunk_count = chunk_count
        self.per_chunk_delay_s = per_chunk_delay_s
        self.chunks_generated = 0
        self.calls = 0

    def synthesize(self, text: str):
        self.calls += 1
        for i in range(self.chunk_count):
            time.sleep(self.per_chunk_delay_s)
            self.chunks_generated += 1
            yield _FakePiperAudioChunk(
                audio_int16_bytes=b"\x01\x00" * 220,
                sample_rate=22050,
                sample_channels=1,
            )


class _SlowASRProvider(ASRProvider):
    provider_name = "fake-asr"

    def __init__(self, delay_s: float = 0.02) -> None:
        self._delay_s = delay_s

    async def transcribe_stream(self, request: ASRRequest) -> AsyncIterator[ASRTranscriptEvent]:
        await asyncio.sleep(self._delay_s)
        yield ASRTranscriptEvent(
            text=f"utterance {request.turn_id}",
            seq=0,
            is_final=True,
        )


class _SessionAwareTextLLM(TextLLMProvider):
    provider_name = "fake-llm"

    def __init__(self, per_token_delay_s: float = 0.015) -> None:
        self._delay_s = per_token_delay_s

    async def stream_response(self, request: TextLLMRequest) -> AsyncIterator[TextLLMChunk]:
        tokens = ["Hello ", f"from {request.session_id}. ", "Done."]
        for idx, tok in enumerate(tokens):
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            await asyncio.sleep(self._delay_s)
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            yield TextLLMChunk(
                delta=tok,
                seq=idx,
                is_final=(idx == len(tokens) - 1),
            )


class _SlowTTSProvider(TTSProvider):
    provider_name = "fake-tts"

    def __init__(self, per_chunk_delay_s: float = 0.02) -> None:
        self._delay_s = per_chunk_delay_s

    async def stream_audio(self, request: TTSRequest) -> AsyncIterator[TTSAudioChunk]:
        chunks = 0
        async for text_chunk in request.text_stream:
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            await asyncio.sleep(self._delay_s)
            if request.cancel_event is not None and request.cancel_event.is_set():
                return
            yield TTSAudioChunk(
                audio=b"\x02\x00" * 320,
                sample_rate=16000,
                channels=1,
                encoding="pcm_s16le",
                seq=chunks,
                is_final=False,
            )
            chunks += 1
        if request.cancel_event is not None and request.cancel_event.is_set():
            return
        yield TTSAudioChunk(
            audio=b"",
            sample_rate=16000,
            channels=1,
            encoding="pcm_s16le",
            seq=chunks,
            is_final=True,
        )


def _make_utterance(session_id: str, utt_id: int) -> CompletedUtterance:
    s_i16 = np.ones(512, dtype=np.int16)
    s_f32 = (s_i16.astype(np.float32)) / 32768.0
    pcm = s_i16.tobytes()
    frames = [
        AudioPacket(
            sequence=i,
            timestamp_us=utt_id * 1_000_000 + i * 32_000,
            pcm_bytes=pcm,
            samples_int16=s_i16,
            samples_float32=s_f32,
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


# ---------------------------------------------------------------------------
# Task 1 & 2: Piper mid-utterance cancellation & lock release
# ---------------------------------------------------------------------------


def test_piper_cancel_before_synthesis_skips_voice_and_releases_lock() -> None:
    voice = _FakePiperVoice(chunk_count=4, per_chunk_delay_s=0.02)
    stop_flag = threading.Event()
    stop_flag.set()

    pcm, sr, ch = _synthesize_piper_pcm(voice, "Hello world", stop_flag=stop_flag)
    assert pcm == b""
    assert sr == 22050
    assert ch == 1
    assert voice.calls == 0
    assert _PIPER_SYNTH_LOCK.acquire(blocking=False)
    _PIPER_SYNTH_LOCK.release()


def test_piper_mid_synthesis_cancellation_aborts_remaining_chunks_and_discards_output() -> None:
    voice = _FakePiperVoice(chunk_count=8, per_chunk_delay_s=0.025)
    stop_flag = threading.Event()

    def _trigger_cancel() -> None:
        time.sleep(0.06)
        stop_flag.set()

    canceller = threading.Thread(target=_trigger_cancel, daemon=True)
    canceller.start()

    pcm, _, _ = _synthesize_piper_pcm(voice, "Long sentence to abort mid stream", stop_flag=stop_flag)
    canceller.join(timeout=1.0)

    assert pcm == b""
    assert 1 <= voice.chunks_generated < 8
    assert _PIPER_SYNTH_LOCK.acquire(blocking=False)
    _PIPER_SYNTH_LOCK.release()


def test_piper_provider_cancel_after_first_chunk_and_immediate_new_turn() -> None:
    async def _run() -> None:
        slow_voice = _FakePiperVoice(chunk_count=6, per_chunk_delay_s=0.03)
        provider = PiperTTSProvider(
            TTSConfig(provider="piper", piper_model_path="/tmp/nonexistent-piper.onnx"),
            voice_loader=lambda *_args: slow_voice,
        )

        async def _two_sentences() -> AsyncIterator[str]:
            yield "First sentence."
            yield "Second sentence."

        cancel_event = asyncio.Event()
        chunks_turn1: list[TTSAudioChunk] = []

        async def _consume_turn1() -> None:
            req1 = TTSRequest(
                session_id="s1",
                turn_id="turn_1",
                request_id="req_1",
                text_stream=_two_sentences(),
                cancel_event=cancel_event,
            )
            async for chunk in provider.stream_audio(req1):
                chunks_turn1.append(chunk)
                if not chunk.is_final:
                    cancel_event.set()

        await asyncio.wait_for(_consume_turn1(), timeout=2.0)
        assert len(chunks_turn1) == 1
        assert chunks_turn1[0].is_final is False

        # Immediately run a new turn with a fast voice; lock must be free and turn 2 must succeed.
        fast_voice = _FakePiperVoice(chunk_count=2, per_chunk_delay_s=0.005)
        provider_fast = PiperTTSProvider(
            TTSConfig(provider="piper", piper_model_path="/tmp/nonexistent-piper.onnx"),
            voice_loader=lambda *_args: fast_voice,
        )

        async def _one_sentence() -> AsyncIterator[str]:
            yield "Fresh turn."

        chunks_turn2: list[TTSAudioChunk] = []
        req2 = TTSRequest(
            session_id="s1",
            turn_id="turn_2",
            request_id="req_2",
            text_stream=_one_sentence(),
            cancel_event=asyncio.Event(),
        )
        async for chunk in provider_fast.stream_audio(req2):
            chunks_turn2.append(chunk)

        assert len(chunks_turn2) == 2
        assert chunks_turn2[0].audio != b""
        assert chunks_turn2[-1].is_final is True

    asyncio.run(_run())


def test_piper_rapid_interruptions_never_deadlock() -> None:
    async def _run() -> None:
        voice = _FakePiperVoice(chunk_count=5, per_chunk_delay_s=0.02)
        provider = PiperTTSProvider(
            TTSConfig(provider="piper", piper_model_path="/tmp/nonexistent-piper.onnx"),
            voice_loader=lambda *_args: voice,
        )

        for i in range(5):
            cancel_event = asyncio.Event()

            async def _text() -> AsyncIterator[str]:
                yield f"Rapid utterance {i}."

            async def _cancel_soon(ev: asyncio.Event = cancel_event) -> None:
                await asyncio.sleep(0.015)
                ev.set()

            t = asyncio.create_task(_cancel_soon())
            req = TTSRequest(
                session_id="s_rapid",
                turn_id=f"turn_{i}",
                request_id=f"req_{i}",
                text_stream=_text(),
                cancel_event=cancel_event,
            )
            out = [c async for c in provider.stream_audio(req)]
            await t
            assert all(not c.is_final for c in out)

        # Wait briefly for the final in-flight worker chunk to exit and release _PIPER_SYNTH_LOCK
        acquired = False
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            if _PIPER_SYNTH_LOCK.acquire(blocking=False):
                acquired = True
                _PIPER_SYNTH_LOCK.release()
                break
            await asyncio.sleep(0.01)
        assert acquired is True

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Task 1 & 5: Two concurrent sessions + isolated interruption
# ---------------------------------------------------------------------------


def test_two_concurrent_sessions_progress_and_isolated_interruption() -> None:
    async def _run() -> None:
        mgr = SessionManager()
        session_a = mgr.create_session()
        session_b = mgr.create_session()
        events_a: list[dict[str, object]] = []
        events_b: list[dict[str, object]] = []
        audio_a: list[QueuedBinaryAudio] = []
        audio_b: list[QueuedBinaryAudio] = []

        async def _enqueue_a(item: QueuedBinaryAudio, cancel_ev: asyncio.Event, _t: float) -> bool:
            if cancel_ev.is_set():
                return False
            audio_a.append(item)
            return True

        async def _enqueue_b(item: QueuedBinaryAudio, cancel_ev: asyncio.Event, _t: float) -> bool:
            if cancel_ev.is_set():
                return False
            audio_b.append(item)
            return True

        coord_a = TextFirstInferenceCoordinator(
            session=session_a,
            asr_provider=_SlowASRProvider(0.02),
            text_llm_provider=_SessionAwareTextLLM(0.02),
            tts_provider=_SlowTTSProvider(0.02),
            vlm_provider=MockVLMProvider(),
            dispatch_json=events_a.append,
            enqueue_binary_audio=_enqueue_a,
            purge_turn_audio=lambda _seq: 0,
        )
        coord_b = TextFirstInferenceCoordinator(
            session=session_b,
            asr_provider=_SlowASRProvider(0.02),
            text_llm_provider=_SessionAwareTextLLM(0.02),
            tts_provider=_SlowTTSProvider(0.02),
            vlm_provider=MockVLMProvider(),
            dispatch_json=events_b.append,
            enqueue_binary_audio=_enqueue_b,
            purge_turn_audio=lambda _seq: 0,
        )

        coord_a.start()
        coord_b.start()
        try:
            await session_a.utterance_buffer.queue.put(_make_utterance(session_a.session_id, 1))
            await session_b.utterance_buffer.queue.put(_make_utterance(session_b.session_id, 1))

            # Wait briefly so both turns start, then interrupt ONLY Session A.
            await asyncio.sleep(0.04)
            coord_a.cancel_active_turn("barge_in")

            # Wait for Session B to finish its turn cleanly.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if any(e.get("type") == "tts_completed" for e in events_b):
                    break
                await asyncio.sleep(0.01)

            assert any(e.get("type") == "inference_cancelled" for e in events_a), f"events_a={events_a}"
            assert any(e.get("type") == "tts_completed" for e in events_b), f"events_b={events_b}"
            assert not any(e.get("type") == "inference_cancelled" for e in events_b)
            assert any(a.is_final for a in audio_b)
        finally:
            await coord_a.stop()
            await coord_b.stop()

    asyncio.run(_run())


def test_moonshine_streaming_interleaves_two_sessions() -> None:
    """Verify two MoonshineStreamingSession instances can interleave frame ingestion without blocking each other."""
    async def _run() -> None:
        events: list[str] = []

        class _FakeStream:
            def __init__(self, name: str) -> None:
                self.name = name

            def start(self) -> None:
                events.append(f"{self.name}:start")

            def add_audio(self, pcm_float: list[float], sample_rate: int) -> None:
                events.append(f"{self.name}:add:{len(pcm_float)}")

            def update_transcription(self, flags: int = 0):
                return SimpleNamespace(lines=[])

            def stop(self) -> None:
                events.append(f"{self.name}:stop")

            def close(self) -> None:
                events.append(f"{self.name}:close")

        class _FakeTranscriber:
            def __init__(self) -> None:
                self._idx = 0

            def create_stream(self, update_interval: float = 0.25):
                self._idx += 1
                return _FakeStream(f"s{self._idx}")

        transcriber = _FakeTranscriber()

        async def _get_transcriber() -> _FakeTranscriber:
            return transcriber

        s1 = MoonshineStreamingSession(
            session_id="sess_1",
            stream_id="s1",
            get_transcriber=_get_transcriber,
            sample_rate=16000,
        )
        s2 = MoonshineStreamingSession(
            session_id="sess_2",
            stream_id="s2",
            get_transcriber=_get_transcriber,
            sample_rate=16000,
        )
        s1.start()
        s2.start()
        frame = np.ones(512, dtype=np.float32) * 0.1
        s1.push_pcm_float32(frame)
        s2.push_pcm_float32(frame)
        await asyncio.sleep(0.02)
        s1.push_pcm_float32(frame)
        s2.push_pcm_float32(frame)
        await s1.finish()
        await s2.finish()

        assert "s1:add:512" in events
        assert "s2:add:512" in events
        assert events.index("s2:add:512") < events.index("s1:stop")

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Task 3 & 5: Backend playback lifecycle synchronization
# ---------------------------------------------------------------------------


def test_playback_state_manager_ordering_duplicates_and_cancellation() -> None:
    mgr = PlaybackStateManager()
    turn1 = mgr.start_turn("turn_001")
    assert mgr.on_playback_started(turn1) is True
    assert mgr.is_playing is True
    assert mgr.active_turn_id == "turn_001"

    mgr.on_playback_ended("turn_001")
    assert mgr.is_playing is False
    assert mgr.active_turn_id is None

    # Duplicate playback_ended is a safe no-op
    mgr.on_playback_ended("turn_001")
    assert mgr.is_playing is False

    # Cancelled turn rejects subsequent playback_started
    turn2 = mgr.start_turn("turn_002")
    cancel_ev = mgr.cancel_active_turn("barge_in")
    assert cancel_ev is not None
    assert cancel_ev["turn_id"] == turn2
    assert mgr.on_playback_started(turn2) is False
    assert mgr.is_playing is False


def test_websocket_playback_lifecycle_and_disconnect_reset() -> None:
    client = TestClient(app)
    resp = client.post("/api/session")
    assert resp.status_code == 201
    sid = resp.json()["session_id"]

    session = session_manager.get_session(sid)
    assert session is not None

    with client.websocket_connect(f"/ws/audio/{sid}") as ws:
        # Start a turn and notify playback_started -> playback_ended
        session.playback.start_turn("turn_ws_1")
        ws.send_json({"type": "playback_started", "turn_id": "turn_ws_1"})
        # Wait briefly for server recv loop to process message
        time.sleep(0.05)
        assert session.playback.is_playing is True
        assert session.playback.active_turn_id == "turn_ws_1"

        ws.send_json({"type": "playback_ended", "turn_id": "turn_ws_1"})
        time.sleep(0.05)
        assert session.playback.is_playing is False
        assert session.playback.active_turn_id is None

        # Cancelled turn sending playback_started triggers stop_playback back to client
        session.playback.start_turn("turn_ws_2")
        session.playback.cancel_active_turn("barge_in")
        ws.send_json({"type": "playback_started", "turn_id": "turn_ws_2"})
        reply = ws.receive_json()
        assert reply["type"] == "stop_playback"
        assert reply["turn_id"] == "turn_ws_2"

        # Leave turn_ws_3 active across WS disconnect -> disconnect resets playback
        session.playback.start_turn("turn_ws_3")
        ws.send_json({"type": "playback_started", "turn_id": "turn_ws_3"})
        time.sleep(0.05)
        assert session.playback.is_playing is True

    # After WS disconnect, reset_audio_pipeline resets playback
    time.sleep(0.05)
    assert session.playback.is_playing is False
    assert session.playback.active_turn_id is None

    del_resp = client.delete(f"/api/session/{sid}")
    assert del_resp.status_code == 200
    assert session_manager.get_session(sid) is None


def test_session_deletion_during_active_playback() -> None:
    client = TestClient(app)
    resp = client.post("/api/session")
    assert resp.status_code == 201
    sid = resp.json()["session_id"]
    session = session_manager.get_session(sid)
    assert session is not None

    session.playback.start_turn("turn_del_1")
    assert session.playback.on_playback_started("turn_del_1") is True
    assert session.playback.is_playing is True

    del_resp = client.delete(f"/api/session/{sid}")
    assert del_resp.status_code == 200
    assert session_manager.get_session(sid) is None
