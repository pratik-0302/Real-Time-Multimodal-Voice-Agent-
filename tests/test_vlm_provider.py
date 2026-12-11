"""Unit and contract tests for Phase 3 VLMProvider, GeminiVLMProvider, and MockVLMProvider."""

import asyncio
import json
import os
import struct
import sys
from pathlib import Path
import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.config import (
    InferenceConfig,
    InferenceLimitsConfig,
    ProviderConfigError,
    VLMConfig,
)
from app.inference.vlm import (
    GeminiVLMProvider,
    MockVLMProvider,
    VLMError,
    VLMImageInput,
    VLMRequest,
    VLMTimeoutError,
    VLMUsage,
    VLMValidationError,
    compute_serialized_request_bytes,
    reconstruct_pcm16_wav,
    validate_and_prepare_vlm_payload,
)


def _pcm16_silence(num_samples: int = 1600) -> bytes:
    return b"\x00\x00" * num_samples


def _make_request(**overrides) -> VLMRequest:
    defaults = {
        "session_id": "sess_1",
        "turn_id": "turn_001",
        "request_id": "req-1234",
        "pcm_audio": _pcm16_silence(1600),
        "utterance_start_us": 1_000_000,
        "utterance_end_us": 1_100_000,
        "sample_rate": 16000,
        "channels": 1,
        "frames": (),
    }
    defaults.update(overrides)
    return VLMRequest(**defaults)


def test_vlm_config_validation_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ProviderConfigError):
        VLMConfig(provider="gemini", gemini_api_key="")

    cfg = VLMConfig(provider="gemini", gemini_api_key="super-secret-key")
    assert "super-secret-key" not in repr(cfg)
    assert cfg.to_safe_dict()["has_api_key"] is True

    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    loaded = InferenceConfig.from_env()
    assert loaded.vlm.provider == "mock"


def test_reconstruct_pcm16_wav_header_and_validation() -> None:
    pcm = b"\x01\x00\x02\x00" * 100
    wav = reconstruct_pcm16_wav(pcm, sample_rate=16000, channels=1)
    assert len(wav) == 44 + len(pcm)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"
    sr, = struct.unpack("<I", wav[24:28])
    assert sr == 16000

    with pytest.raises(VLMValidationError):
        reconstruct_pcm16_wav(b"")
    with pytest.raises(VLMValidationError):
        reconstruct_pcm16_wav(b"\x00\x01\x02")  # unaligned
    with pytest.raises(VLMValidationError):
        reconstruct_pcm16_wav(pcm, sample_rate=24000)
    with pytest.raises(VLMValidationError):
        reconstruct_pcm16_wav(pcm, channels=2)


def test_vlm_payload_chronological_and_base64_limits() -> None:
    # Non-chronological frames rejected
    bad_req = _make_request(
        frames=(
            VLMImageInput(payload=b"\xff\xd8\xff", encoding="jpeg", timestamp_us=2_000_000),
            VLMImageInput(payload=b"\xff\xd8\xff", encoding="jpeg", timestamp_us=1_000_000),
        )
    )
    with pytest.raises(VLMValidationError, match="chronological"):
        validate_and_prepare_vlm_payload(bad_req)

    # Base64 serialized request limit trims oldest non-scene-change frames
    limits = InferenceLimitsConfig(
        max_vlm_audio_bytes=10_000,
        max_vlm_image_bytes=5_000,
        max_vlm_total_raw_bytes=10_000,
        max_vlm_serialized_request_bytes=12_000,
    )
    req = _make_request(
        pcm_audio=_pcm16_silence(500),  # 1000 bytes
        frames=(
            VLMImageInput(payload=b"a" * 3000, encoding="jpeg", timestamp_us=100, is_scene_change=False),
            VLMImageInput(payload=b"b" * 3000, encoding="jpeg", timestamp_us=200, is_scene_change=True),
            VLMImageInput(payload=b"c" * 3000, encoding="webp", timestamp_us=300, is_scene_change=False),
        ),
    )
    _wav, kept = validate_and_prepare_vlm_payload(req, limits)
    assert len(kept) == 2
    assert kept[0].timestamp_us == 200  # scene-change frame preserved
    assert kept[1].timestamp_us == 300


def test_mock_vlm_provider_streaming_and_cancellation() -> None:
    async def _run() -> None:
        provider = MockVLMProvider(
            tokens=("Hi ", "world."),
            usage=VLMUsage(prompt_tokens=10, candidates_tokens=2, total_tokens=12),
        )
        chunks = [c async for c in provider.stream_response(_make_request())]
        assert [c.delta for c in chunks if not c.is_final] == ["Hi ", "world."]
        assert chunks[-1].is_final is True
        assert chunks[-1].usage == VLMUsage(10, 2, 12)

        cancel_ev = asyncio.Event()
        slow = MockVLMProvider(tokens=("one ", "two ", "three"), token_delay_s=0.02)
        collected = []
        async for chunk in slow.stream_response(_make_request(cancel_event=cancel_ev)):
            collected.append(chunk)
            cancel_ev.set()
        assert len(collected) == 1

    asyncio.run(_run())


def test_gemini_vlm_provider_sse_and_error_handling() -> None:
    captured: dict[str, object] = {}

    async def _handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key_header"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        sse_body = (
            'data: {"candidates": [{"content": {"parts": [{"text": "Hello "}]}}]}\n\n'
            'data: {"candidates": [{"content": {"parts": [{"text": "vision."}]}, "finishReason": "STOP"}], '
            '"usageMetadata": {"promptTokenCount": 42, "candidatesTokenCount": 5, "totalTokenCount": 47}}\n\n'
        ).encode("utf-8")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "x-goog-request-id": "gem-req-9"},
            content=sse_body,
        )

    async def _run() -> None:
        cfg = VLMConfig(provider="gemini", gemini_api_key="test-gemini-key", gemini_model="gemini-2.5-flash")
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            provider = GeminiVLMProvider(cfg, client=client)
            req = _make_request(
                frames=(VLMImageInput(payload=b"\xff\xd8\xff\xe0", encoding="jpeg", timestamp_us=1_000_000),)
            )
            chunks = [c async for c in provider.stream_response(req)]
            assert [c.delta for c in chunks if not c.is_final] == ["Hello ", "vision."]
            assert chunks[-1].is_final is True
            assert chunks[-1].usage == VLMUsage(42, 5, 47)
            assert chunks[-1].provider_request_id == "gem-req-9"
            assert "test-gemini-key" not in str(captured["url"])
            assert captured["api_key_header"] == "test-gemini-key"
            parts = captured["body"]["contents"][0]["parts"]  # type: ignore[index]
            assert parts[1]["inlineData"]["mimeType"] == "image/jpeg"
            assert parts[2]["inlineData"]["mimeType"] == "audio/wav"

        async def _timeout_handler(_req: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout_handler)) as client:
            provider = GeminiVLMProvider(cfg, client=client)
            with pytest.raises(VLMTimeoutError):
                _ = [c async for c in provider.stream_response(_make_request())]

        async def _err_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(429, text="rate limited")

        async with httpx.AsyncClient(transport=httpx.MockTransport(_err_handler)) as client:
            provider = GeminiVLMProvider(cfg, client=client)
            with pytest.raises(VLMError, match="HTTP 429"):
                _ = [c async for c in provider.stream_response(_make_request())]

    asyncio.run(_run())


def test_vlm_hardening_nan_inf_actual_serialized_size_scene_change_and_sse_error() -> None:
    # 1. NaN and infinite timeouts rejected
    for bad_timeout in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        with pytest.raises(ProviderConfigError):
            VLMConfig(provider="mock", timeout_s=bad_timeout)
        with pytest.raises(ProviderConfigError):
            InferenceLimitsConfig(audio_backpressure_timeout_s=bad_timeout)

    # 2. Actual compact JSON UTF-8 serialized size includes system prompt
    req_small = _make_request(pcm_audio=_pcm16_silence(400))
    wav_small = reconstruct_pcm16_wav(req_small.pcm_audio)
    size_no_sys = compute_serialized_request_bytes(req_small, wav_small, [], system_prompt="")
    sys_prompt = "S" * 5000
    size_with_sys = compute_serialized_request_bytes(
        req_small, wav_small, [], system_prompt=sys_prompt
    )
    assert size_with_sys >= size_no_sys + 5000

    # If system_prompt pushes serialized size past limit and no removable frames exist -> error
    tight_limits = InferenceLimitsConfig(
        max_vlm_audio_bytes=1_000,
        max_vlm_image_bytes=1_000,
        max_vlm_total_raw_bytes=1_000,
        max_vlm_serialized_request_bytes=size_no_sys + 200,
    )
    with pytest.raises(VLMValidationError, match="no removable non-scene-change frames"):
        validate_and_prepare_vlm_payload(req_small, tight_limits, system_prompt=sys_prompt)

    # 3. All remaining frames being scene-change frames -> raises VLMValidationError
    sc_req = _make_request(
        pcm_audio=_pcm16_silence(400),
        frames=(
            VLMImageInput(payload=b"x" * 4000, encoding="jpeg", timestamp_us=100, is_scene_change=True),
            VLMImageInput(payload=b"y" * 4000, encoding="jpeg", timestamp_us=200, is_scene_change=True),
        ),
    )
    sc_limits = InferenceLimitsConfig(
        max_vlm_audio_bytes=10_000,
        max_vlm_image_bytes=5_000,
        max_vlm_total_raw_bytes=10_000,
        max_vlm_serialized_request_bytes=10_000,
    )
    with pytest.raises(VLMValidationError, match="no removable non-scene-change frames"):
        validate_and_prepare_vlm_payload(sc_req, sc_limits)

    # 4. Top-level Gemini SSE error event raises VLMError without leaking API key
    async def _sse_err_handler(_req: httpx.Request) -> httpx.Response:
        sse = b'data: {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Backend overloaded"}}\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    async def _run_sse_err() -> None:
        cfg = VLMConfig(provider="gemini", gemini_api_key="secret-gem-key")
        async with httpx.AsyncClient(transport=httpx.MockTransport(_sse_err_handler)) as client:
            provider = GeminiVLMProvider(cfg, client=client)
            with pytest.raises(VLMError, match="Backend overloaded") as exc_info:
                _ = [c async for c in provider.stream_response(_make_request())]
            assert "secret-gem-key" not in str(exc_info.value)

    asyncio.run(_run_sse_err())


@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set")
def test_live_gemini_vlm_optional() -> None:
    async def _run() -> None:
        cfg = VLMConfig(
            provider="gemini",
            gemini_api_key=os.environ["GEMINI_API_KEY"],
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        )
        provider = GeminiVLMProvider(cfg)
        chunks = [c async for c in provider.stream_response(_make_request())]
        assert any(c.is_final for c in chunks)

    asyncio.run(_run())
