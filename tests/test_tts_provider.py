"""Unit and contract tests for Phase 3 TTSProvider, ElevenLabsTTSProvider, and MockTTSProvider."""

import asyncio
import base64
import json
import os
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.config import ProviderConfigError, TTSConfig
from app.inference.tts import (
    ElevenLabsTTSProvider,
    MockTTSProvider,
    TTSAudioChunk,
    TTSError,
    TTSRequest,
    TTSTimeoutError,
    TTSValidationError,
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
