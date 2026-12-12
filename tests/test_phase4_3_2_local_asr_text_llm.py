"""Regression tests for Phase 4.3.2: MoonshineASRProvider & OpenAICompatibleTextLLMProvider."""

import asyncio
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import sys
import time
import wave

import httpx
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.asr import (
    ASRError,
    ASRRequest,
    ASRValidationError,
    MoonshineASRProvider,
    _default_moonshine_loader,
    clear_moonshine_cache,
)
from app.inference.audio_framing import parse_tts_audio_frame
from app.inference.config import InferenceConfig, ProviderConfigError
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import (
    OpenAICompatibleTextLLMProvider,
    TextLLMError,
    TextLLMRequest,
    TextLLMTimeoutError,
    TextLLMValidationError,
)
from app.inference.tts import MockTTSProvider
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider
from app.main import OutgoingEventQueue
from app.session import AudioPacket, CompletedUtterance, SessionManager
from app.video.frame_buffer import VideoFrame


def _make_pcm(samples: int = 3200, amp: int = 500) -> bytes:
    arr = np.full(samples, amp, dtype="<i2")
    return arr.tobytes()


def _make_dummy_pkt(seq: int = 0, ts_us: int = 100_000) -> AudioPacket:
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
    Image.new("RGB", (64, 64), color=rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@dataclass
class _FakeLine:
    text: str


@dataclass
class _FakeResult:
    lines: list[_FakeLine]


class _FakeMoonshineStream:
    def __init__(self, step_texts: list[str], final_text: str) -> None:
        self._step_texts = list(step_texts)
        self._final_text = final_text
        self._idx = 0
        self.started = False
        self.stopped = False
        self.closed = False
        self.added_samples = 0

    def start(self) -> None:
        self.started = True

    def add_audio(self, samples: list[float], sample_rate: int) -> None:
        assert sample_rate == 16000
        self.added_samples += len(samples)

    def update_transcription(self) -> _FakeResult:
        if self.stopped:
            return _FakeResult(lines=[_FakeLine(self._final_text)] if self._final_text else [])
        if self._idx < len(self._step_texts):
            txt = self._step_texts[self._idx]
            self._idx += 1
            return _FakeResult(lines=[_FakeLine(txt)] if txt else [])
        return _FakeResult(lines=[_FakeLine(self._final_text)] if self._final_text else [])

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class _FakeMoonshineTranscriber:
    def __init__(self, step_texts: list[str], final_text: str) -> None:
        self._step_texts = step_texts
        self._final_text = final_text
        self.streams: list[_FakeMoonshineStream] = []
        self.closed = False

    def create_stream(self) -> _FakeMoonshineStream:
        st = _FakeMoonshineStream(self._step_texts, self._final_text)
        self.streams.append(st)
        return st

    def close(self) -> None:
        self.closed = True


def test_moonshine_validation_and_loader_errors(tmp_path: Path) -> None:
    with pytest.raises(ASRValidationError):
        MoonshineASRProvider(chunk_samples=0)
    with pytest.raises(ASRValidationError):
        MoonshineASRProvider(max_audio_bytes=0)

    async def _run() -> None:
        p = MoonshineASRProvider(
            transcriber_factory=lambda *_a: _FakeMoonshineTranscriber([], "")
        )
        with pytest.raises(ASRValidationError, match="Empty PCM"):
            _ = [e async for e in p.transcribe_stream(ASRRequest("s", "t", "r", b""))]
        with pytest.raises(ASRValidationError, match="even byte length"):
            _ = [e async for e in p.transcribe_stream(ASRRequest("s", "t", "r", b"\x00\x01\x02"))]

        p_small = MoonshineASRProvider(
            max_audio_bytes=16,
            transcriber_factory=lambda *_a: _FakeMoonshineTranscriber([], ""),
        )
        with pytest.raises(ASRValidationError, match="exceeds max_audio_bytes"):
            _ = [e async for e in p_small.transcribe_stream(ASRRequest("s", "t", "r", b"\x00" * 32))]

    asyncio.run(_run())

    # Isolate the filesystem validation from the optional moonshine-voice package.
    import sys
    from types import SimpleNamespace

    fake_module = SimpleNamespace(
        ModelArch=SimpleNamespace(
            TINY="tiny", BASE="base", TINY_STREAMING="tiny_streaming",
            BASE_STREAMING="base_streaming", SMALL_STREAMING="small_streaming",
            MEDIUM_STREAMING="medium_streaming",
        )
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(sys.modules, "moonshine_voice", fake_module)
    try:
        missing_dir = tmp_path / "does_not_exist"
        with pytest.raises(ASRError, match="model path not found"):
            _default_moonshine_loader(str(missing_dir), "tiny_streaming", "en")

        with pytest.raises(ASRValidationError, match="Unsupported Moonshine model_arch"):
            _default_moonshine_loader("", "invalid_arch", "en")
    finally:
        monkeypatch.undo()


def test_moonshine_partial_final_ordering_and_cancellation() -> None:
    async def _run() -> None:
        # 1. Deduplicated partials + final ordering
        tr = _FakeMoonshineTranscriber(
            step_texts=["", "Hello", "Hello", "Hello world"],
            final_text="Hello world!",
        )
        provider = MoonshineASRProvider(
            chunk_samples=1600,
            transcriber_factory=lambda *_a: tr,
        )
        events = [
            e
            async for e in provider.transcribe_stream(
                ASRRequest("s1", "t1", "r1", _make_pcm(6400))
            )
        ]
        assert [e.text for e in events] == ["Hello", "Hello world", "Hello world!"]
        assert [e.is_final for e in events] == [False, False, True]
        assert [e.seq for e in events] == [0, 1, 2]
        assert len(tr.streams) == 1
        assert tr.streams[0].started is True
        assert tr.streams[0].stopped is True
        assert tr.streams[0].closed is True
        await provider.aclose()
        assert tr.closed is True

        # 2. Cancellation during model load
        def _slow_loader(*_a):
            time.sleep(0.15)
            return _FakeMoonshineTranscriber(["late"], "late")

        slow_provider = MoonshineASRProvider(transcriber_factory=_slow_loader)
        cancel_ev = asyncio.Event()
        cancel_ev.set()
        out = [
            e
            async for e in slow_provider.transcribe_stream(
                ASRRequest("s2", "t2", "r2", _make_pcm(3200), cancel_event=cancel_ev)
            )
        ]
        assert out == []

        # 3. Cancellation mid-stream still closes stream
        tr_mid = _FakeMoonshineTranscriber(
            step_texts=["Part one", "Part two", "Part three"],
            final_text="Part three",
        )
        mid_provider = MoonshineASRProvider(
            chunk_samples=1600,
            transcriber_factory=lambda *_a: tr_mid,
        )
        mid_cancel = asyncio.Event()
        seen: list[str] = []
        async for ev in mid_provider.transcribe_stream(
            ASRRequest("s3", "t3", "r3", _make_pcm(6400), cancel_event=mid_cancel)
        ):
            seen.append(ev.text)
            mid_cancel.set()
        assert seen == ["Part one"]
        assert tr_mid.streams[0].closed is True

    asyncio.run(_run())


def test_openai_compatible_text_llm_validation_and_sse() -> None:
    with pytest.raises(TextLLMValidationError):
        OpenAICompatibleTextLLMProvider(base_url="")
    with pytest.raises(TextLLMValidationError):
        OpenAICompatibleTextLLMProvider(base_url="https://api.example.com/v1", model="")
    with pytest.raises(TextLLMValidationError):
        OpenAICompatibleTextLLMProvider(base_url="https://api.example.com/v1", timeout_s=0.0)
    with pytest.raises(TextLLMValidationError):
        OpenAICompatibleTextLLMProvider(base_url="https://api.example.com/v1", max_tokens=0)

    p1 = OpenAICompatibleTextLLMProvider(base_url="https://api.example.com/v1/")
    assert p1.build_endpoint_url() == "https://api.example.com/v1/chat/completions"
    p2 = OpenAICompatibleTextLLMProvider(base_url="https://api.example.com/v1/chat/completions")
    assert p2.build_endpoint_url() == "https://api.example.com/v1/chat/completions"

    async def _run() -> None:
        captured: dict[str, object] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            sse_payload = (
                'data: {"choices":[{"delta":{"content":"I see "},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"a silver laptop."},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=sse_payload)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.example.com/openai/v1",
                api_key="test-secret-key",
                model="llama-3.1-8b-instant",
                client=client,
            )
            with pytest.raises(TextLLMValidationError):
                _ = [c async for c in llm.stream_response(TextLLMRequest("s", "t", "r", "  "))]

            chunks = [
                c
                async for c in llm.stream_response(
                    TextLLMRequest(
                        session_id="s1",
                        turn_id="t1",
                        request_id="r1",
                        transcript="What is on my desk?",
                        visual_context_text="A silver laptop.",
                        visual_context_is_fresh=True,
                        visual_context_age_ms=250.0,
                    )
                )
            ]

        assert captured["url"] == "https://api.example.com/openai/v1/chat/completions"
        assert captured["auth"] == "Bearer test-secret-key"
        body = captured["body"]
        assert isinstance(body, dict)
        assert body["model"] == "llama-3.1-8b-instant"
        assert body["stream"] is True
        assert "Visual context (fresh, 250 ms ago): A silver laptop." in body["messages"][1]["content"]
        assert [(c.delta, c.is_final, c.seq) for c in chunks] == [
            ("I see ", False, 0),
            ("a silver laptop.", False, 1),
            ("", True, 2),
        ]
        assert chunks[-1].finish_reason == "stop"

    asyncio.run(_run())


def test_openai_compatible_text_llm_errors_bounds_and_cancellation() -> None:
    async def _run() -> None:
        # 1. HTTP 500 error
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(500, content=b"boom"))
        ) as c500:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.example.com/v1", client=c500
            )
            with pytest.raises(TextLLMError, match="HTTP 500"):
                _ = [c async for c in llm.stream_response(TextLLMRequest("s", "t", "r", "hi"))]

        # 2. SSE error payload
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, content=b'data: {"error":{"message":"rate limit"}}\n\n')
            )
        ) as cerr:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.example.com/v1", client=cerr
            )
            with pytest.raises(TextLLMError, match="SSE error"):
                _ = [c async for c in llm.stream_response(TextLLMRequest("s", "t", "r", "hi"))]

        # 3. Timeout error
        def _timeout_handler(_r: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout_handler)) as ctout:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.example.com/v1", timeout_s=1.5, client=ctout
            )
            with pytest.raises(TextLLMTimeoutError, match="timed out"):
                _ = [c async for c in llm.stream_response(TextLLMRequest("s", "t", "r", "hi"))]

        # 4. Bounded max_response_chars
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    content=b'data: {"choices":[{"delta":{"content":"abcdefghij"}}]}\n\n',
                )
            )
        ) as cbound:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.example.com/v1", max_response_chars=4, client=cbound
            )
            chunks = [c async for c in llm.stream_response(TextLLMRequest("s", "t", "r", "hi"))]
            assert "".join(c.delta for c in chunks) == "abcd"
            assert chunks[-1].is_final is True

        # 5. Cancellation mid-stream
        class _SlowStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"delta":{"content":"First "}}]}\n\n'
                await asyncio.sleep(5.0)
                yield b'data: {"choices":[{"delta":{"content":"Second"}}]}\n\n'

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, stream=_SlowStream()))
        ) as cslow:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.example.com/v1", client=cslow
            )
            cancel_ev = asyncio.Event()
            seen: list[str] = []
            async for chunk in llm.stream_response(
                TextLLMRequest("s", "t", "r", "hi", cancel_event=cancel_ev)
            ):
                seen.append(chunk.delta)
                cancel_ev.set()
            assert seen == ["First "]

    asyncio.run(_run())


def test_phase4_3_2_config_validation_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("ASR_PROVIDER", "moonshine")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TEXT_LLM_BASE_URL", "")
    with pytest.raises(ProviderConfigError, match="TEXT_LLM_BASE_URL"):
        InferenceConfig.from_env()

    secret = "gsk_super_secret_should_never_leak"
    monkeypatch.setenv("TEXT_LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("TEXT_LLM_API_KEY", secret)
    monkeypatch.setenv("TEXT_LLM_MODEL", "llama-3.1-8b-instant")
    cfg = InferenceConfig.from_env()
    safe = cfg.to_safe_dict()
    assert safe["asr_provider"] == "moonshine"
    assert safe["text_llm_provider"] == "openai_compatible"
    assert safe["has_text_llm_api_key"] is True
    assert secret not in repr(cfg)
    assert secret not in json.dumps(safe)


def test_text_first_coordinator_moonshine_openai_barge_in_and_visual_expiry() -> None:
    async def _run() -> None:
        sm = SessionManager()
        s1 = sm.create_session()
        s2 = sm.create_session()

        # Populate visual frame on s1
        s1.video_buffer.push(
            VideoFrame(
                sequence=1,
                timestamp_us=1_000_000,
                width=64,
                height=64,
                encoding="image/jpeg",
                payload=_make_jpeg((20, 120, 200)),
            )
        )

        # Fake Moonshine + OpenAI-compatible HTTP transport
        tr = _FakeMoonshineTranscriber(["What is"], "What is that?")
        asr = MoonshineASRProvider(chunk_samples=1600, transcriber_factory=lambda *_a: tr)

        seen_prompts: list[str] = []

        def _llm_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_prompts.append(body["messages"][1]["content"])
            sse = (
                'data: {"choices":[{"delta":{"content":"Not sure what is visible right now."},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=sse)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_llm_handler)) as client:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.example.com/v1",
                api_key="test-key",
                client=client,
            )
            tts = MockTTSProvider(chunk_delay_s=0.0)
            vlm = MockVLMProvider(["A coffee mug."])

            # 1-second max_age_us; force updated_at_ns to 5s ago so visual context is stale
            from app.inference.visual_context import VisualContextEntry

            vc1 = VisualContextManager(max_age_us=1_000_000)
            vc1._latest = VisualContextEntry(
                description="A coffee mug.",
                captured_timestamp_us=1_000_000,
                updated_at_ns=time.perf_counter_ns() - 5_000_000_000,
                frame_sequence=1,
            )

            vc2 = VisualContextManager(max_age_us=5_000_000)
            vc2.update_context(
                description="A keyboard.",
                captured_timestamp_us=100_000,
                frame_sequence=1,
            )

            events1: list[dict[str, object]] = []
            frames1: list[bytes] = []

            async def _enqueue1(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
                if ce.is_set() or not s1.playback.is_turn_valid(item.turn_id):
                    return False
                frames1.append(item.raw_bytes)
                return True

            coord1 = TextFirstInferenceCoordinator(
                session=s1,
                asr_provider=asr,
                text_llm_provider=llm,
                tts_provider=tts,
                vlm_provider=vlm,
                dispatch_json=lambda ev: events1.append(ev),
                enqueue_binary_audio=_enqueue1,
                purge_turn_audio=lambda _turn_seq: 0,
                limits=InferenceConfig().limits,
                visual_context=vc1,
            )

            events2: list[dict[str, object]] = []
            frames2: list[bytes] = []
            purged_turns2: list[int] = []

            async def _enqueue2(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
                if ce.is_set() or not s2.playback.is_turn_valid(item.turn_id):
                    return False
                frames2.append(item.raw_bytes)
                return True

            def _purge2(turn_seq: int) -> int:
                purged_turns2.append(turn_seq)
                return 0

            coord2 = TextFirstInferenceCoordinator(
                session=s2,
                asr_provider=MoonshineASRProvider(
                    chunk_samples=1600,
                    transcriber_factory=lambda *_a: _FakeMoonshineTranscriber(["Check"], "Check s2."),
                ),
                text_llm_provider=llm,
                tts_provider=tts,
                vlm_provider=vlm,
                dispatch_json=lambda ev: events2.append(ev),
                enqueue_binary_audio=_enqueue2,
                purge_turn_audio=_purge2,
                limits=InferenceConfig().limits,
                visual_context=vc2,
            )

            coord1.start()
            coord2.start()

            try:
                # 1. Expired visual context on s1
                utt1 = CompletedUtterance(
                    session_id=s1.session_id,
                    utterance_id=1,
                    frames=[_make_dummy_pkt(0, 4_800_000), _make_dummy_pkt(1, 4_832_000)],
                    preroll_frames=0,
                    start_timestamp_us=4_800_000,
                    end_timestamp_us=5_000_000,
                    start_sequence=0,
                    end_sequence=1,
                    reason="hangover_complete",
                    incomplete=False,
                )
                await coord1.handle_utterance(utt1)

                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if frames1 and parse_tts_audio_frame(frames1[-1]).is_final:
                        break
                    await asyncio.sleep(0.01)
                assert frames1, f"Expected frames1, got events1={events1}"
                assert parse_tts_audio_frame(frames1[-1]).is_final is True
                assert any(
                    "Visual context: unavailable or expired." in p and "A coffee mug." not in p
                    for p in seen_prompts
                )

                # 2. Barge-in / supersession on s2
                utt2 = CompletedUtterance(
                    session_id=s2.session_id,
                    utterance_id=1,
                    frames=[_make_dummy_pkt(0, 100_000)],
                    preroll_frames=0,
                    start_timestamp_us=100_000,
                    end_timestamp_us=200_000,
                    start_sequence=0,
                    end_sequence=0,
                    reason="hangover_complete",
                    incomplete=False,
                )
                utt3 = CompletedUtterance(
                    session_id=s2.session_id,
                    utterance_id=2,
                    frames=[_make_dummy_pkt(1, 300_000)],
                    preroll_frames=0,
                    start_timestamp_us=300_000,
                    end_timestamp_us=400_000,
                    start_sequence=1,
                    end_sequence=1,
                    reason="hangover_complete",
                    incomplete=False,
                )
                await coord2.handle_utterance(utt2)
                await asyncio.sleep(0.01)
                await coord2.handle_utterance(utt3)

                deadline2 = time.monotonic() + 3.0
                s2_final_turns: set[int] = set()
                while time.monotonic() < deadline2:
                    for fb in frames2:
                        parsed = parse_tts_audio_frame(fb)
                        if parsed.is_final:
                            s2_final_turns.add(parsed.turn_seq)
                    if 2 in s2_final_turns:
                        break
                    await asyncio.sleep(0.01)
                assert 2 in s2_final_turns
            finally:
                await coord1.stop()
                await coord2.stop()

    asyncio.run(_run())


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_ASR_TESTS") != "1",
    reason="Set RUN_LIVE_ASR_TESTS=1 to run live Moonshine ONNX ASR test",
)
def test_live_moonshine_asr_optional() -> None:
    piper_model = Path(__file__).resolve().parents[1] / "models/piper/en_US-ljspeech-medium.onnx"
    if not piper_model.exists():
        pytest.skip(f"Missing Piper voice model to synthesize test speech: {piper_model}")
    from piper_tts import PiperVoice

    voice = PiperVoice.load(str(piper_model))
    pcm22k = b"".join(c.audio_int16_bytes for c in voice.synthesize("Turn on the light."))
    f22k = np.frombuffer(pcm22k, dtype="<i2").astype(np.float32) / 32768.0
    n16k = max(1, int(len(f22k) * 16000 / 22050))
    f16k = np.interp(np.linspace(0, len(f22k) - 1, n16k), np.arange(len(f22k)), f22k)
    pcm = (np.clip(f16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    async def _run() -> None:
        provider = MoonshineASRProvider(
            model_arch=os.getenv("MOONSHINE_MODEL_ARCH", "tiny_streaming"),
            language=os.getenv("ASR_LANGUAGE", "en"),
        )
        events = [
            e
            async for e in provider.transcribe_stream(
                ASRRequest("live_s", "live_t", "live_r", pcm)
            )
        ]
        assert events
        assert events[-1].is_final is True
        assert len(events[-1].text.strip()) > 0
        clear_moonshine_cache()

    asyncio.run(_run())
