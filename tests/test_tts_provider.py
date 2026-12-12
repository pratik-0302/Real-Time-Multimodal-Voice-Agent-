"""Unit and contract tests for Phase 3 TTSProvider, ElevenLabsTTSProvider, and MockTTSProvider."""

import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path
import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.config import ProviderConfigError, TTSConfig
from app.inference.tts import (
    ElevenLabsTTSProvider,
    GeminiTTSProvider,
    MockTTSProvider,
    PiperTTSProvider,
    TTSAudioChunk,
    TTSError,
    TTSRequest,
    TTSTimeoutError,
    TTSValidationError,
    clear_piper_voice_cache,
    validate_tts_audio_params,
    validate_tts_chunk,
)


async def _async_words(*words: str):
    for w in words:
        yield w


def test_tts_config_validation_and_secret_redaction() -> None:
    with pytest.raises(ProviderConfigError):
        TTSConfig(provider="elevenlabs", elevenlabs_api_key="")
    with pytest.raises(ProviderConfigError):
        TTSConfig(provider="mock", elevenlabs_output_format="mp3_44100")

    cfg = TTSConfig(provider="elevenlabs", elevenlabs_api_key="el-secret-key")
    assert "el-secret-key" not in repr(cfg)
    assert cfg.to_safe_dict()["has_api_key"] is True


def test_tts_audio_param_and_chunk_validation() -> None:
    validate_tts_audio_params(24000, 1, "pcm_s16le")
    with pytest.raises(TTSValidationError):
        validate_tts_audio_params(8000, 1, "pcm_s16le")
    with pytest.raises(TTSValidationError):
        validate_tts_audio_params(24000, 3, "pcm_s16le")
    with pytest.raises(TTSValidationError):
        validate_tts_audio_params(24000, 1, "opus")

    # Sequence gap rejected
    with pytest.raises(TTSValidationError, match="Non-contiguous"):
        validate_tts_chunk(
            TTSAudioChunk(audio=b"\x00\x00", seq=1, sample_rate=24000, channels=1, encoding="pcm_s16le"),
            expected_seq=0,
        )

    # Unaligned pcm_s16le rejected
    with pytest.raises(TTSValidationError, match="aligned"):
        validate_tts_chunk(
            TTSAudioChunk(audio=b"\x00\x01\x02", seq=0, sample_rate=24000, channels=1, encoding="pcm_s16le"),
            expected_seq=0,
        )

    # Unaligned pcm_f32le stereo (requires multiple of 8 bytes) rejected
    with pytest.raises(TTSValidationError, match="aligned"):
        validate_tts_chunk(
            TTSAudioChunk(audio=b"\x00" * 4, seq=0, sample_rate=24000, channels=2, encoding="pcm_f32le"),
            expected_seq=0,
        )

    # Final marker must have empty payload
    with pytest.raises(TTSValidationError, match="empty payload"):
        validate_tts_chunk(
            TTSAudioChunk(audio=b"\x00\x00", seq=0, sample_rate=24000, channels=1, encoding="pcm_s16le", is_final=True),
            expected_seq=0,
        )


def test_mock_tts_provider_streaming_and_cancellation() -> None:
    async def _run() -> None:
        provider = MockTTSProvider(sample_rate=24000, channels=1, encoding="pcm_s16le")
        req = TTSRequest(
            session_id="s1",
            turn_id="turn_001",
            request_id="req-1",
            text_stream=_async_words("Hello ", "world."),
        )
        chunks = [c async for c in provider.stream_audio(req)]
        assert len(chunks) == 3  # 2 audio chunks + 1 final marker
        assert [c.seq for c in chunks] == [0, 1, 2]
        assert chunks[-1].is_final is True
        assert chunks[-1].audio == b""

        cancel_ev = asyncio.Event()
        slow = MockTTSProvider(chunk_delay_s=0.02)
        cancel_req = TTSRequest(
            session_id="s1",
            turn_id="turn_002",
            request_id="req-2",
            text_stream=_async_words("one", "two", "three"),
            cancel_event=cancel_ev,
        )
        seen = []
        async for ch in slow.stream_audio(cancel_req):
            seen.append(ch)
            cancel_ev.set()
        assert len(seen) == 1

    asyncio.run(_run())


class _FakeElevenLabsWS:
    def __init__(self, responses: list[str], delay_s: float = 0.0) -> None:
        self.sent: list[dict[str, object]] = []
        self._responses = list(responses)
        self._delay_s = delay_s

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    async def recv(self) -> str:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if not self._responses:
            return json.dumps({"isFinal": True})
        return self._responses.pop(0)


def test_elevenlabs_tts_provider_bos_handshake_streaming_and_errors() -> None:
    async def _run() -> None:
        pcm_a = b"\x10\x00\x20\x00" * 10
        pcm_b = b"\x30\x00\x40\x00" * 10
        fake_ws = _FakeElevenLabsWS(
            [
                json.dumps({"audio": base64.b64encode(pcm_a).decode("ascii")}),
                json.dumps({"audio": base64.b64encode(pcm_b).decode("ascii"), "isFinal": True}),
            ]
        )
        captured_uri: dict[str, str] = {}

        def _connect(uri: str, **_kwargs):
            captured_uri["uri"] = uri
            return fake_ws

        cfg = TTSConfig(
            provider="elevenlabs",
            elevenlabs_api_key="el-key-test",
            elevenlabs_voice_id="voice123",
            elevenlabs_model_id="eleven_flash_v2_5",
            elevenlabs_output_format="pcm_24000",
            timeout_s=0.5,
        )
        provider = ElevenLabsTTSProvider(cfg, connect_fn=_connect)
        req = TTSRequest(
            session_id="s1",
            turn_id="turn_001",
            request_id="req-el-1",
            text_stream=_async_words("Hello ", "ElevenLabs."),
        )
        chunks = [c async for c in provider.stream_audio(req)]
        assert "output_format=pcm_24000" in captured_uri["uri"]
        assert [c.seq for c in chunks] == [0, 1, 2]
        assert chunks[0].audio == pcm_a
        assert chunks[1].audio == pcm_b
        assert chunks[2].is_final is True and chunks[2].audio == b""

        # Verify BOS initialization message sent before text deltas
        assert fake_ws.sent[0]["text"] == " "
        assert "voice_settings" in fake_ws.sent[0]
        assert fake_ws.sent[1]["text"] == "Hello "
        assert fake_ws.sent[1]["try_trigger_generation"] is True
        assert fake_ws.sent[-1]["text"] == ""

        # API error frame raises TTSError
        err_ws = _FakeElevenLabsWS([json.dumps({"error": "quota exceeded"})])
        err_provider = ElevenLabsTTSProvider(cfg, connect_fn=lambda *_a, **_kw: err_ws)
        with pytest.raises(TTSError, match="quota exceeded"):
            _ = [
                c
                async for c in err_provider.stream_audio(
                    TTSRequest("s1", "t1", "r2", _async_words("hi"))
                )
            ]

        # Timeout raises TTSTimeoutError
        slow_ws = _FakeElevenLabsWS([], delay_s=0.1)
        timeout_cfg = TTSConfig(
            provider="elevenlabs",
            elevenlabs_api_key="el-key-test",
            timeout_s=0.02,
        )
        timeout_provider = ElevenLabsTTSProvider(
            timeout_cfg, connect_fn=lambda *_a, **_kw: slow_ws
        )
        with pytest.raises(TTSTimeoutError):
            _ = [
                c
                async for c in timeout_provider.stream_audio(
                    TTSRequest("s1", "t1", "r3", _async_words("hi"))
                )
            ]

    asyncio.run(_run())


def test_tts_hardening_config_url_encoding_and_stream_failures() -> None:
    import time
    import websockets

    # 1. NaN / inf / empty model_id / empty voice_id rejected
    for bad_timeout in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        with pytest.raises(ProviderConfigError):
            TTSConfig(provider="mock", timeout_s=bad_timeout)
    with pytest.raises(ProviderConfigError):
        TTSConfig(provider="mock", elevenlabs_model_id="   ")
    with pytest.raises(ProviderConfigError):
        TTSConfig(provider="mock", elevenlabs_voice_id="   ")
    with pytest.raises(ProviderConfigError):
        TTSConfig(provider="mock", stability=float("nan"))

    # 2. Safe URL path and query encoding
    cfg_enc = TTSConfig(
        provider="elevenlabs",
        elevenlabs_api_key="el-secret-99",
        elevenlabs_voice_id="voice/with spaces?x=1",
        elevenlabs_model_id="eleven_flash_v2_5",
        elevenlabs_output_format="pcm_24000",
        timeout_s=2.0,
    )
    provider_enc = ElevenLabsTTSProvider(cfg_enc)
    uri = provider_enc.build_uri()
    assert "voice%2Fwith%20spaces%3Fx%3D1" in uri
    assert "el-secret-99" not in uri

    async def _run_cases() -> None:
        cfg = TTSConfig(
            provider="elevenlabs",
            elevenlabs_api_key="el-secret-99",
            timeout_s=2.0,
        )

        # 3. Cancellation while ElevenLabs recv() is blocked returns promptly (< 0.2s, not 2.0s timeout)
        class _BlockedRecvWS:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return None

            async def send(self, _raw: str) -> None:
                return None

            async def recv(self) -> str:
                await asyncio.sleep(10.0)
                return json.dumps({"isFinal": True})

        cancel_recv = asyncio.Event()
        p_recv = ElevenLabsTTSProvider(cfg, connect_fn=lambda *_a, **_kw: _BlockedRecvWS())
        t0 = time.perf_counter()

        async def _trigger_cancel(ev: asyncio.Event) -> None:
            await asyncio.sleep(0.03)
            ev.set()

        trig = asyncio.create_task(_trigger_cancel(cancel_recv))
        chunks = [
            c
            async for c in p_recv.stream_audio(
                TTSRequest("s1", "t1", "r-cancel-recv", _async_words("hello"), cancel_event=cancel_recv)
            )
        ]
        await trig
        elapsed = time.perf_counter() - t0
        assert chunks == []
        assert elapsed < 0.3

        # 4. Cancellation while ElevenLabs send() is blocked returns promptly
        class _BlockedSendWS:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return None

            async def send(self, _raw: str) -> None:
                await asyncio.sleep(10.0)

            async def recv(self) -> str:
                await asyncio.sleep(10.0)
                return json.dumps({"isFinal": True})

        cancel_send = asyncio.Event()
        p_send = ElevenLabsTTSProvider(cfg, connect_fn=lambda *_a, **_kw: _BlockedSendWS())
        t1 = time.perf_counter()
        trig2 = asyncio.create_task(_trigger_cancel(cancel_send))
        chunks2 = [
            c
            async for c in p_send.stream_audio(
                TTSRequest("s1", "t1", "r-cancel-send", _async_words("hello"), cancel_event=cancel_send)
            )
        ]
        await trig2
        assert chunks2 == []
        assert (time.perf_counter() - t1) < 0.3

        # 5. Sender task failure propagates promptly while recv() is blocked
        class _FailSecondSendWS:
            def __init__(self) -> None:
                self.calls = 0

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return None

            async def send(self, _raw: str) -> None:
                self.calls += 1
                if self.calls >= 2:
                    raise RuntimeError("sender boom")

            async def recv(self) -> str:
                await asyncio.sleep(10.0)
                return json.dumps({"isFinal": True})

        p_fail_send = ElevenLabsTTSProvider(cfg, connect_fn=lambda *_a, **_kw: _FailSecondSendWS())
        with pytest.raises(RuntimeError, match="sender boom"):
            _ = [
                c
                async for c in p_fail_send.stream_audio(
                    TTSRequest("s1", "t1", "r-send-fail", _async_words("hello"))
                )
            ]

        # 6. Premature WebSocket closure without isFinal: true raises TTSError
        class _PrematureCloseWS:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return None

            async def send(self, _raw: str) -> None:
                return None

            async def recv(self) -> str:
                raise websockets.exceptions.ConnectionClosedOK(None, None)

        p_premature = ElevenLabsTTSProvider(cfg, connect_fn=lambda *_a, **_kw: _PrematureCloseWS())
        with pytest.raises(TTSError, match="prematurely without isFinal"):
            _ = [
                c
                async for c in p_premature.stream_audio(
                    TTSRequest("s1", "t1", "r-premature", _async_words("hello"))
                )
            ]

        # 7. Invalid Base64 payload raises TTSError
        bad_b64_ws = _FakeElevenLabsWS([json.dumps({"audio": "not-valid-base64!!!"})])
        p_b64 = ElevenLabsTTSProvider(cfg, connect_fn=lambda *_a, **_kw: bad_b64_ws)
        with pytest.raises(TTSError, match="Invalid Base64"):
            _ = [
                c
                async for c in p_b64.stream_audio(
                    TTSRequest("s1", "t1", "r-b64", _async_words("hello"))
                )
            ]

    asyncio.run(_run_cases())


@pytest.mark.skipif(not os.getenv("ELEVENLABS_API_KEY"), reason="ELEVENLABS_API_KEY not set")
def test_live_elevenlabs_tts_optional() -> None:
    async def _run() -> None:
        cfg = TTSConfig(
            provider="elevenlabs",
            elevenlabs_api_key=os.environ["ELEVENLABS_API_KEY"],
            elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
        )
        provider = ElevenLabsTTSProvider(cfg)
        req = TTSRequest("s1", "t1", "req-live", _async_words("Hello."))
        chunks = [c async for c in provider.stream_audio(req)]
        assert any(not c.is_final and len(c.audio) > 0 for c in chunks)
        assert chunks[-1].is_final is True

    asyncio.run(_run())


def test_gemini_tts_provider_streaming_errors_and_cancellation() -> None:
    pcm_chunk_a = base64.b64encode(b"\x01\x00\x02\x00").decode("ascii")
    pcm_chunk_b = base64.b64encode(b"\x03\x00\x04\x00").decode("ascii")

    class _FakeSSEResponse:
        def __init__(self, lines: list[str], status_code: int = 200, err_body: str = "") -> None:
            self._lines = lines
            self.status_code = status_code
            self._err_body = err_body
            self.closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def aread(self) -> bytes:
            return self._err_body.encode("utf-8")

        async def aclose(self) -> None:
            self.closed = True

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class _FakeBlockedSSEResponse(_FakeSSEResponse):
        async def aiter_lines(self):
            yield self._lines[0]
            await asyncio.sleep(5.0)

    class _FakeAsyncClient:
        def __init__(self, resp_factory):
            self._resp_factory = resp_factory

        def stream(self, method: str, url: str, headers=None, json=None):
            return self._resp_factory()

        async def aclose(self) -> None:
            return None

    async def _run() -> None:
        cfg = TTSConfig(provider="gemini", gemini_api_key="test-key")

        # 1. Valid SSE streaming
        ok_lines = [
            "data: " + json.dumps({
                "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/l16; rate=24000; channels=1", "data": pcm_chunk_a}}]}}]
            }),
            "data: " + json.dumps({
                "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/l16; rate=24000; channels=1", "data": pcm_chunk_b}}]}}]
            }),
        ]
        p_ok = GeminiTTSProvider(cfg, client=_FakeAsyncClient(lambda: _FakeSSEResponse(ok_lines)))
        chunks = [c async for c in p_ok.stream_audio(TTSRequest("s1", "t1", "r1", _async_words("Hello")))]
        assert len(chunks) == 3
        assert chunks[0].audio == b"\x01\x00\x02\x00"
        assert chunks[1].audio == b"\x03\x00\x04\x00"
        assert chunks[2].is_final is True

        # 2. Invalid Base64 raises TTSError
        bad_b64_lines = [
            "data: " + json.dumps({
                "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/l16; rate=24000; channels=1", "data": "!!bad!!"}}]}}]
            }),
        ]
        p_b64 = GeminiTTSProvider(cfg, client=_FakeAsyncClient(lambda: _FakeSSEResponse(bad_b64_lines)))
        with pytest.raises(TTSError, match="Invalid Base64"):
            _ = [c async for c in p_b64.stream_audio(TTSRequest("s1", "t1", "r2", _async_words("Hello")))]

        # 3. SSE error payload raises TTSError
        err_lines = ["data: " + json.dumps({"error": {"message": "quota exceeded"}})]
        p_err = GeminiTTSProvider(cfg, client=_FakeAsyncClient(lambda: _FakeSSEResponse(err_lines)))
        with pytest.raises(TTSError, match="quota exceeded"):
            _ = [c async for c in p_err.stream_audio(TTSRequest("s1", "t1", "r3", _async_words("Hello")))]

        # 4. Timeout raises TTSTimeoutError
        def _raise_timeout():
            raise httpx.ReadTimeout("timed out")

        p_to = GeminiTTSProvider(cfg, client=_FakeAsyncClient(_raise_timeout))
        with pytest.raises(TTSTimeoutError):
            _ = [c async for c in p_to.stream_audio(TTSRequest("s1", "t1", "r4", _async_words("Hello")))]

        # 5. Mid-stream cancellation closes response promptly
        blocked_stream = _FakeBlockedSSEResponse(ok_lines[:1])
        p_cancel = GeminiTTSProvider(cfg, client=_FakeAsyncClient(lambda: blocked_stream))
        cancel_ev = asyncio.Event()
        seen = []
        t0 = time.perf_counter()
        async for ch in p_cancel.stream_audio(
            TTSRequest("s1", "t1", "r5", _async_words("Hello"), cancel_event=cancel_ev)
        ):
            seen.append(ch)
            cancel_ev.set()
        assert len(seen) == 1
        assert (time.perf_counter() - t0) < 0.3
        assert blocked_stream.closed is True

    asyncio.run(_run())


@pytest.mark.skipif(
    not (os.getenv("RUN_LIVE_TTS_TESTS") == "1" and os.getenv("GEMINI_API_KEY")),
    reason="RUN_LIVE_TTS_TESTS=1 and GEMINI_API_KEY required for live Gemini TTS test",
)
def test_live_gemini_tts_optional() -> None:
    async def _run() -> None:
        cfg = TTSConfig(
            provider="gemini",
            gemini_api_key=os.environ["GEMINI_API_KEY"],
            gemini_tts_model=os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts"),
            gemini_voice_name=os.getenv("GEMINI_TTS_VOICE", "Kore"),
        )
        provider = GeminiTTSProvider(cfg)
        chunks = [c async for c in provider.stream_audio(TTSRequest("s1", "t1", "r-live-tts", _async_words("Hello.")))]
        assert any(not c.is_final and len(c.audio) > 0 for c in chunks)
        assert chunks[-1].is_final is True

    asyncio.run(_run())


def test_piper_tts_provider_offline_streaming_caching_errors_and_cancellation() -> None:
    clear_piper_voice_cache()
    load_calls = 0

    class FakePiperChunk:
        def __init__(self, pcm: bytes, sr: int = 22050, ch: int = 1) -> None:
            self.audio_int16_bytes = pcm
            self.sample_rate = sr
            self.sample_channels = ch

    class FakeVoice:
        def __init__(self, delay_s: float = 0.0) -> None:
            self.delay_s = delay_s

        def synthesize(self, text: str):
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            yield FakePiperChunk(b"\x01\x00\x02\x00\x03\x00\x04\x00\x05\x00\x06\x00")

    def fake_loader(model_path: str, config_path: str | None) -> FakeVoice:
        nonlocal load_calls
        load_calls += 1
        return FakeVoice()

    async def _run() -> None:
        cfg = TTSConfig(
            provider="piper",
            piper_model_path="models/piper/fake.onnx",
            piper_chunk_bytes=4,
        )
        provider = PiperTTSProvider(cfg, voice_loader=fake_loader)
        assert load_calls == 0

        chunks = [
            c
            async for c in provider.stream_audio(
                TTSRequest("s1", "t1", "r1", _async_words("Hello", "world."))
            )
        ]
        assert load_calls == 1
        non_final = [c for c in chunks if not c.is_final]
        assert len(non_final) == 6
        assert all(len(c.audio) == 4 and c.sample_rate == 22050 and c.channels == 1 for c in non_final)
        assert [c.seq for c in chunks] == list(range(7))
        assert chunks[-1].is_final is True
        assert chunks[-1].audio == b""

        # Second utterance on the same provider reuses loaded voice without reloading
        _ = [
            c
            async for c in provider.stream_audio(
                TTSRequest("s1", "t2", "r2", _async_words("Second turn."))
            )
        ]
        assert load_calls == 1

        # Missing model raises TTSError gracefully
        # Inject a fake Piper module so the default loader reaches filesystem
        # validation without requiring the optional piper-tts distribution.
        import sys
        from types import SimpleNamespace

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setitem(sys.modules, "piper_tts", SimpleNamespace(PiperVoice=object()))
        missing_provider = PiperTTSProvider(
            TTSConfig(provider="piper", piper_model_path="/nonexistent/missing.onnx")
        )
        with pytest.raises(TTSError, match="not found"):
            _ = [
                c
                async for c in missing_provider.stream_audio(
                    TTSRequest("s1", "t3", "r3", _async_words("Test."))
                )
            ]
        monkeypatch.undo()

        # Mid-synthesis cancellation returns promptly without waiting for slow synthesis
        slow_provider = PiperTTSProvider(cfg, voice_loader=lambda m, c: FakeVoice(delay_s=2.0))
        cancel_ev = asyncio.Event()

        async def _cancel_soon() -> None:
            await asyncio.sleep(0.03)
            cancel_ev.set()

        t0 = time.perf_counter()
        canceller = asyncio.create_task(_cancel_soon())
        seen = [
            c
            async for c in slow_provider.stream_audio(
                TTSRequest("s1", "t4", "r4", _async_words("Slow"), cancel_event=cancel_ev)
            )
        ]
        await canceller
        assert seen == []
        assert (time.perf_counter() - t0) < 0.4

    asyncio.run(_run())


_PIPER_MODEL = Path(__file__).resolve().parents[1] / "models/piper/en_US-ljspeech-medium.onnx"


@pytest.mark.skipif(
    not (
        os.getenv("RUN_LIVE_TTS_TESTS") == "1"
        and _PIPER_MODEL.is_file()
    ),
    reason="RUN_LIVE_TTS_TESTS=1 and local Piper model required",
)
def test_live_piper_tts_optional() -> None:
    clear_piper_voice_cache()

    async def _run() -> None:
        cfg = TTSConfig(
            provider="piper",
            piper_model_path=str(_PIPER_MODEL),
            piper_chunk_bytes=8192,
        )
        provider = PiperTTSProvider(cfg)
        chunks = [
            c
            async for c in provider.stream_audio(
                TTSRequest("s1", "t1", "r-piper", _async_words("Hello from local Piper."))
            )
        ]
        assert any(not c.is_final and len(c.audio) > 0 for c in chunks)
        assert chunks[-1].is_final is True
        assert chunks[-1].sample_rate == 22050

    asyncio.run(_run())
