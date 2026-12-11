"""Regression tests for Phase 4.3.6: 429 Retry-After, no-duplicate-retry, and conversation history."""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.asr import MockASRProvider
from app.inference.config import InferenceConfig, ProviderConfigError
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import (
    MockTextLLMProvider,
    OpenAICompatibleTextLLMProvider,
    TextLLMProvider,
    TextLLMRateLimitError,
    TextLLMRequest,
    _parse_retry_after_seconds,
)
from app.inference.tts import MockTTSProvider
from app.inference.vlm import MockVLMProvider
from app.session import AudioPacket, CompletedUtterance, SessionManager


def _make_pkt(seq: int = 0, ts_us: int = 100_000) -> AudioPacket:
    arr = np.full(512, 256, dtype=np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=ts_us,
        pcm_bytes=arr.tobytes(),
        samples_int16=arr,
        samples_float32=arr.astype(np.float32) / 32768.0,
    )


def test_retry_config_validation_and_header_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("ASR_PROVIDER", "mock")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "mock")
    monkeypatch.setenv("TEXT_LLM_MAX_RETRIES", "2")
    monkeypatch.setenv("TEXT_LLM_RETRY_BASE_DELAY_MS", "250")
    monkeypatch.setenv("TEXT_LLM_RETRY_MAX_DELAY_MS", "1500")
    cfg = InferenceConfig.from_env()
    assert cfg.text_llm_max_retries == 2
    assert cfg.text_llm_retry_base_delay_ms == 250
    assert cfg.text_llm_retry_max_delay_ms == 1500

    monkeypatch.setenv("TEXT_LLM_RETRY_MAX_DELAY_MS", "100")
    with pytest.raises(ProviderConfigError, match="TEXT_LLM_RETRY_MAX_DELAY_MS"):
        InferenceConfig.from_env()

    assert _parse_retry_after_seconds(httpx.Headers({"Retry-After": "1.5"})) == 1.5
    assert _parse_retry_after_seconds(httpx.Headers({"x-ratelimit-reset-requests": "450ms"})) == pytest.approx(0.45)
    assert _parse_retry_after_seconds(httpx.Headers({"x-ratelimit-reset-tokens": "2s"})) == 2.0
    assert _parse_retry_after_seconds(httpx.Headers({})) is None


def test_429_retry_before_generation_max_retries_and_cancellation() -> None:
    async def _run() -> None:
        # 1. Pre-generation 429 succeeds on retry without duplicating output
        calls = {"n": 0}

        def _handler_recover(_r: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.02"}, content=b"rate limit")
            return httpx.Response(
                200,
                content=b'data: {"choices":[{"delta":{"content":"Recovered."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_recover)) as c1:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk_secret",
                max_retries=2,
                retry_base_delay_ms=10,
                retry_max_delay_ms=100,
                client=c1,
            )
            chunks = [c async for c in llm.stream_response(TextLLMRequest("s", "t", "r", "Hi"))]
            assert calls["n"] == 2
            assert "".join(c.delta for c in chunks) == "Recovered."

        # 2. Exhausting max_retries raises recoverable TextLLMRateLimitError
        calls2 = {"n": 0}

        def _handler_always_429(_r: httpx.Request) -> httpx.Response:
            calls2["n"] += 1
            return httpx.Response(429, headers={"Retry-After": "0.01"}, content=b"limit")

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_always_429)) as c2:
            llm2 = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk_secret",
                max_retries=2,
                retry_base_delay_ms=10,
                retry_max_delay_ms=50,
                client=c2,
            )
            with pytest.raises(TextLLMRateLimitError) as exc_info:
                _ = [c async for c in llm2.stream_response(TextLLMRequest("s", "t", "r", "Hi"))]
            assert calls2["n"] == 3  # 1 initial + 2 retries
            assert exc_info.value.recoverable is True
            assert exc_info.value.retry_after_s == 0.01
            assert "gsk_secret" not in str(exc_info.value)

        # 3. Cancellation interrupts backoff immediately
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(429, headers={"Retry-After": "5.0"}, content=b"limit")
            )
        ) as c3:
            llm3 = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk_secret",
                max_retries=2,
                retry_base_delay_ms=1000,
                retry_max_delay_ms=5000,
                client=c3,
            )
            cancel_ev = asyncio.Event()

            async def _cancel_soon() -> None:
                await asyncio.sleep(0.03)
                cancel_ev.set()

            asyncio.create_task(_cancel_soon())
            out = [
                c
                async for c in llm3.stream_response(
                    TextLLMRequest("s", "t", "r", "Hi", cancel_event=cancel_ev)
                )
            ]
            assert out == []

    asyncio.run(_run())


def test_conversation_history_correctness_isolation_and_failure_safety() -> None:
    async def _run() -> None:
        sm = SessionManager()
        s1 = sm.create_session()
        s2 = sm.create_session()

        seen_histories: list[tuple[tuple[str, str], ...]] = []
        fail_next = {"flag": False}

        class _TrackingLLM(TextLLMProvider):
            async def stream_response(self, request: TextLLMRequest):
                seen_histories.append(request.history)
                if fail_next["flag"]:
                    raise TextLLMRateLimitError("Rate limit", retry_after_s=1.0, recoverable=True)
                from app.inference.text_llm import TextLLMChunk

                yield TextLLMChunk(delta=f"Answer to {request.transcript}", seq=0, is_final=False)
                yield TextLLMChunk(delta="", seq=1, is_final=True, finish_reason="stop")

        ev1: list[dict[str, object]] = []
        ev2: list[dict[str, object]] = []

        async def _enq(_item: QueuedBinaryAudio, _ce: asyncio.Event, _t: float) -> bool:
            return True

        c1 = TextFirstInferenceCoordinator(
            session=s1,
            asr_provider=MockASRProvider("Turn one question."),
            text_llm_provider=_TrackingLLM(),
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=MockVLMProvider(["Desk"]),
            dispatch_json=lambda e: ev1.append(e),
            enqueue_binary_audio=_enq,
            purge_turn_audio=lambda _t: 0,
        )
        c2 = TextFirstInferenceCoordinator(
            session=s2,
            asr_provider=MockASRProvider("Session two question."),
            text_llm_provider=MockTextLLMProvider(),
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=MockVLMProvider(["Desk"]),
            dispatch_json=lambda e: ev2.append(e),
            enqueue_binary_audio=_enq,
            purge_turn_audio=lambda _t: 0,
        )
        c1.start()
        c2.start()

        try:
            # Turn 1 succeeds -> added once to s1 history
            u1 = CompletedUtterance(s1.session_id, 1, [_make_pkt()], 0, 100_000, 132_000, 0, 0, "hangover", False)
            await c1.handle_utterance(u1)
            for _ in range(100):
                if s1.metrics.inference_turns_completed >= 1:
                    break
                await asyncio.sleep(0.01)
            assert len(c1.conversation_history) == 2
            assert c1.conversation_history[0] == ("user", "Turn one question.")
            assert c1.conversation_history[1] == ("assistant", "Answer to Turn one question.")
            assert c2.conversation_history == []

            # Turn 2 fails with 429 -> emits structured rate_limit error, does NOT pollute history
            fail_next["flag"] = True
            u2 = CompletedUtterance(s1.session_id, 2, [_make_pkt()], 0, 200_000, 232_000, 1, 1, "hangover", False)
            await c1.handle_utterance(u2)
            for _ in range(100):
                if any(e.get("type") == "inference_error" for e in ev1):
                    break
                await asyncio.sleep(0.01)
            err_ev = next(e for e in ev1 if e.get("type") == "inference_error")
            assert err_ev["error_code"] == "rate_limit"
            assert err_ev["recoverable"] is True
            assert err_ev["retry_after_s"] == 1.0
            assert len(c1.conversation_history) == 2

            # Turn 3 succeeds -> receives Turn 1 history, not failed Turn 2
            fail_next["flag"] = False
            u3 = CompletedUtterance(s1.session_id, 3, [_make_pkt()], 0, 300_000, 332_000, 2, 2, "hangover", False)
            await c1.handle_utterance(u3)
            for _ in range(100):
                if s1.metrics.inference_turns_completed >= 2:
                    break
                await asyncio.sleep(0.01)
            assert seen_histories[-1] == (
                ("user", "Turn one question."),
                ("assistant", "Answer to Turn one question."),
            )
            assert len(c1.conversation_history) == 4
        finally:
            await c1.stop()
            await c2.stop()
            assert c1.conversation_history == []

    asyncio.run(_run())
