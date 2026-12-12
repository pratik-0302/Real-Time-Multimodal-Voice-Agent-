"""Phase 6 ASR accuracy, transcript quality guard, Whisper adapter, and pause regression tests."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

import httpx
import numpy as np

from app.audio.packet_parser import AudioPacket
from app.audio.state_machine import SpeechState, SpeechStateMachine, VADConfig
from app.inference.asr import (
    ASRError,
    ASRProvider,
    ASRRequest,
    ASRTimeoutError,
    ASRTranscriptEvent,
    GroqWhisperASRProvider,
)
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import TextLLMChunk, TextLLMProvider, TextLLMRequest
from app.inference.transcript_guard import evaluate_transcript_quality
from app.inference.tts import TTSAudioChunk, TTSProvider, TTSRequest
from app.inference.vlm import MockVLMProvider
from app.session import CompletedUtterance, SessionManager


def _make_packet(seq: int, val: float = 0.0) -> AudioPacket:
    f32 = np.full(512, val, dtype=np.float32)
    i16 = np.clip(f32 * 32767.0, -32768, 32767).astype(np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=(seq + 1) * 32_000,
        pcm_bytes=i16.tobytes(),
        samples_int16=i16,
        samples_float32=f32,
    )


def test_transcript_quality_guard_rules() -> None:
    empty = evaluate_transcript_quality("   ")
    assert empty.accepted is False
    assert empty.clarification_prompt is None

    punct = evaluate_transcript_quality("... !?")
    assert punct.accepted is False
    assert punct.reason == "non_lexical_noise"
    assert punct.clarification_prompt is not None

    frag = evaluate_transcript_quality("a")
    assert frag.accepted is False
    assert frag.reason == "too_short_fragment"

    short_ok = evaluate_transcript_quality("Stop")
    assert short_ok.accepted is True
    assert short_ok.normalized_transcript == "Stop"

    inc_short = evaluate_transcript_quality("what is", incomplete=True)
    assert inc_short.accepted is False
    assert inc_short.reason == "incomplete_short_utterance"

    normal = evaluate_transcript_quality("  What is   on my desk? ")
    assert normal.accepted is True
    assert normal.raw_transcript == "  What is   on my desk? "
    assert normal.normalized_transcript == "What is on my desk?"


def test_natural_350ms_pause_bridges_with_hangover_14_and_splits_with_8() -> None:
    def _count_utterances(hangover: int) -> int:
        sm = SpeechStateMachine(VADConfig(hangover_frames=hangover))
        utts = 0
        seq = 0
        # 10 speech frames (320ms), 11 silence frames (352ms pause), 10 speech frames, 16 silence frames
        probs = [0.9] * 10 + [0.1] * 11 + [0.9] * 10 + [0.1] * 16
        for p in probs:
            tr = sm.process_frame(_make_packet(seq), p)
            seq += 1
            if tr.state == SpeechState.SPEECH_END:
                utts += 1
        return utts

    assert _count_utterances(8) == 2
    assert _count_utterances(14) == 1


def test_groq_whisper_adapter_success_timeout_and_secret_redaction() -> None:
    async def _run() -> None:
        def _ok(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"text": "Hello from Whisper."})

        c_ok = httpx.AsyncClient(transport=httpx.MockTransport(_ok))
        p_ok = GroqWhisperASRProvider(api_key="gsk_secret_whisper", client=c_ok)
        evs = [
            e
            async for e in p_ok.transcribe_stream(
                ASRRequest("s", "t", "r", b"\x01\x00" * 1600)
            )
        ]
        await c_ok.aclose()
        assert len(evs) == 1 and evs[0].is_final and evs[0].text == "Hello from Whisper."

        def _err(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": "invalid"})

        c_err = httpx.AsyncClient(transport=httpx.MockTransport(_err))
        p_err = GroqWhisperASRProvider(api_key="gsk_secret_whisper", client=c_err)
        try:
            _ = [
                e
                async for e in p_err.transcribe_stream(
                    ASRRequest("s", "t", "r", b"\x01\x00" * 1600)
                )
            ]
            assert False, "Expected ASRError"
        except ASRError as exc:
            assert "gsk_secret_whisper" not in str(exc)
        finally:
            await c_err.aclose()

        def _to(_req: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timeout")

        c_to = httpx.AsyncClient(transport=httpx.MockTransport(_to))
        p_to = GroqWhisperASRProvider(api_key="gsk_secret_whisper", client=c_to)
        try:
            _ = [
                e
                async for e in p_to.transcribe_stream(
                    ASRRequest("s", "t", "r", b"\x01\x00" * 1600)
                )
            ]
            assert False, "Expected ASRTimeoutError"
        except ASRTimeoutError:
            pass
        finally:
            await c_to.aclose()

    asyncio.run(_run())


def test_coordinator_asks_to_repeat_unclear_transcript_without_calling_llm() -> None:
    async def _run() -> None:
        class _NoiseASR(ASRProvider):
            async def transcribe_stream(self, request: ASRRequest) -> AsyncIterator[ASRTranscriptEvent]:
                yield ASRTranscriptEvent(text="...", seq=0, is_final=True)

        llm_called = False

        class _SpyLLM(TextLLMProvider):
            async def stream_response(self, request: TextLLMRequest) -> AsyncIterator[TextLLMChunk]:
                nonlocal llm_called
                llm_called = True
                yield TextLLMChunk(delta="Should not run", seq=0, is_final=True)

        class _SimpleTTS(TTSProvider):
            async def stream_audio(self, request: TTSRequest) -> AsyncIterator[TTSAudioChunk]:
                async for _ in request.text_stream:
                    yield TTSAudioChunk(
                        audio=b"\x01\x00" * 160,
                        seq=0,
                        sample_rate=16000,
                        channels=1,
                        encoding="pcm_s16le",
                        is_final=False,
                    )
                yield TTSAudioChunk(
                    audio=b"",
                    seq=1,
                    sample_rate=16000,
                    channels=1,
                    encoding="pcm_s16le",
                    is_final=True,
                )

        mgr = SessionManager(max_sessions=4)
        sess = mgr.create_session()
        events: list[dict[str, object]] = []

        async def _enqueue(item: QueuedBinaryAudio, cancel_ev: asyncio.Event, _t: float) -> bool:
            return not cancel_ev.is_set()

        coord = TextFirstInferenceCoordinator(
            session=sess,
            asr_provider=_NoiseASR(),
            text_llm_provider=_SpyLLM(),
            tts_provider=_SimpleTTS(),
            vlm_provider=MockVLMProvider(),
            dispatch_json=events.append,
            enqueue_binary_audio=_enqueue,
            purge_turn_audio=lambda _seq: 0,
        )
        coord.start()
        try:
            frames = [_make_packet(i, 0.1) for i in range(4)]
            utt = CompletedUtterance(
                session_id=sess.session_id,
                utterance_id=1,
                frames=frames,
                preroll_frames=0,
                start_timestamp_us=frames[0].timestamp_us,
                end_timestamp_us=frames[-1].timestamp_us,
                start_sequence=0,
                end_sequence=3,
                reason="vad_silence",
                incomplete=False,
            )
            await sess.utterance_buffer.queue.put(utt)
            for _ in range(100):
                if any(e.get("type") == "tts_completed" for e in events):
                    break
                await asyncio.sleep(0.01)

            assert llm_called is False
            completed = [e for e in events if e.get("type") == "vlm_completed"]
            assert len(completed) == 1
            assert "repeat" in str(completed[0].get("text", "")).lower()
        finally:
            await coord.stop()
            mgr.delete_session(sess.session_id)

    asyncio.run(_run())
