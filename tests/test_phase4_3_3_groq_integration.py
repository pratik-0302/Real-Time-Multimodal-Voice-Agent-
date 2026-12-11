"""Regression tests for Phase 4.3.3: Groq OpenAI-compatible streaming, 429, usage, and isolation."""

import asyncio
import json
import os
from pathlib import Path
import sys

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.asr import MockASRProvider
from app.inference.audio_framing import parse_tts_audio_frame
from app.inference.config import InferenceConfig
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import (
    OpenAICompatibleTextLLMProvider,
    TextLLMError,
    TextLLMRateLimitError,
    TextLLMRequest,
    TextLLMTimeoutError,
)
from app.inference.tts import MockTTSProvider
from app.inference.visual_context import VisualContextManager
from app.inference.vlm import MockVLMProvider
from app.session import AudioPacket, CompletedUtterance, SessionManager
import numpy as np


def _make_dummy_pkt(seq: int = 0, ts_us: int = 100_000) -> AudioPacket:
    arr = np.full(512, 256, dtype=np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=ts_us,
        pcm_bytes=arr.tobytes(),
        samples_int16=arr,
        samples_float32=arr.astype(np.float32) / 32768.0,
    )


def test_groq_api_key_fallback_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "gsk_rotated_test_secret_12345"
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("PIPELINE_MODE", "text_first")
    monkeypatch.setenv("ASR_PROVIDER", "moonshine")
    monkeypatch.setenv("TEXT_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("TEXT_LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("TEXT_LLM_API_KEY", "${GROQ_API_KEY}")
    monkeypatch.setenv("GROQ_API_KEY", secret)
    monkeypatch.setenv("TEXT_LLM_MODEL", "openai/gpt-oss-20b")

    cfg = InferenceConfig.from_env()
    assert cfg.text_llm_api_key == secret
    safe = cfg.to_safe_dict()
    assert safe["has_text_llm_api_key"] is True
    assert secret not in repr(cfg)
    assert secret not in json.dumps(safe)


def test_groq_sse_usage_429_timeout_malformed_and_cancellation() -> None:
    async def _run() -> None:
        # 1. Incremental SSE + x_groq.usage parsing
        sse_ok = (
            'data: {"choices":[{"delta":{"content":"First "},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{"content":"second."},"finish_reason":"stop"}],"x_groq":{"usage":{"prompt_tokens":42,"completion_tokens":7}}}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=sse_ok))
        ) as c_ok:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk_secret_should_not_leak",
                model="openai/gpt-oss-20b",
                client=c_ok,
            )
            chunks = [c async for c in llm.stream_response(TextLLMRequest("s", "t", "r", "Hi"))]
            assert [(c.delta, c.is_final) for c in chunks] == [
                ("First ", False),
                ("second.", False),
                ("", True),
            ]
            assert chunks[-1].input_tokens == 42
            assert chunks[-1].output_tokens == 7

        # 2. HTTP 429 rate-limit handling without leaking Authorization header
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(429, content=b'{"error":{"message":"Rate limit reached"}}')
            )
        ) as c_429:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk_secret_should_not_leak",
                model="openai/gpt-oss-20b",
                client=c_429,
            )
            with pytest.raises(TextLLMRateLimitError, match="429") as exc_info:
                _ = [c async for c in llm.stream_response(TextLLMRequest("s", "t", "r", "Hi"))]
            assert "gsk_secret_should_not_leak" not in str(exc_info.value)

        # 3. Malformed SSE JSON
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"data: {not-json}\n\n"))
        ) as c_bad:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk_secret_should_not_leak",
                client=c_bad,
            )
            with pytest.raises(TextLLMError, match="Malformed"):
                _ = [c async for c in llm.stream_response(TextLLMRequest("s", "t", "r", "Hi"))]

        # 4. Timeout
        def _timeout(_r: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout)) as c_to:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk_secret_should_not_leak",
                timeout_s=1.0,
                client=c_to,
            )
            with pytest.raises(TextLLMTimeoutError):
                _ = [c async for c in llm.stream_response(TextLLMRequest("s", "t", "r", "Hi"))]

        # 5. Cancellation closes active stream
        closed_flag = False

        class _CancellableStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"delta":{"content":"Part 1 "}}]}\n\n'
                await asyncio.sleep(5.0)
                yield b'data: {"choices":[{"delta":{"content":"Part 2"}}]}\n\n'

            async def aclose(self) -> None:
                nonlocal closed_flag
                closed_flag = True

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, stream=_CancellableStream())
            )
        ) as c_can:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk_secret_should_not_leak",
                client=c_can,
            )
            cancel_ev = asyncio.Event()
            seen = []
            async for chunk in llm.stream_response(
                TextLLMRequest("s", "t", "r", "Hi", cancel_event=cancel_ev)
            ):
                seen.append(chunk.delta)
                cancel_ev.set()
            assert seen == ["Part 1 "]
            assert closed_flag is True

    asyncio.run(_run())


def test_groq_multi_session_isolation_and_429_session_survival() -> None:
    async def _run() -> None:
        sm = SessionManager()
        s1 = sm.create_session()
        s2 = sm.create_session()

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if "rate_limit_me" in body["messages"][1]["content"]:
                return httpx.Response(429, content=b'{"error":{"message":"TPM limit"}}')
            sse = (
                'data: {"choices":[{"delta":{"content":"Session two is healthy."},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=sse)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            llm = OpenAICompatibleTextLLMProvider(
                base_url="https://api.groq.com/openai/v1",
                api_key="test-key",
                max_retries=0,
                client=client,
            )
            ev1: list[dict[str, object]] = []
            ev2: list[dict[str, object]] = []
            frames2: list[bytes] = []

            async def _enq1(_item: QueuedBinaryAudio, _ce: asyncio.Event, _t: float) -> bool:
                return True

            async def _enq2(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
                if ce.is_set() or not s2.playback.is_turn_valid(item.turn_id):
                    return False
                frames2.append(item.raw_bytes)
                return True

            c1 = TextFirstInferenceCoordinator(
                session=s1,
                asr_provider=MockASRProvider("rate_limit_me"),
                text_llm_provider=llm,
                tts_provider=MockTTSProvider(chunk_delay_s=0.0),
                vlm_provider=MockVLMProvider(["unused"]),
                dispatch_json=lambda e: ev1.append(e),
                enqueue_binary_audio=_enq1,
                purge_turn_audio=lambda _t: 0,
                visual_context=VisualContextManager(),
            )
            c2 = TextFirstInferenceCoordinator(
                session=s2,
                asr_provider=MockASRProvider("hello"),
                text_llm_provider=llm,
                tts_provider=MockTTSProvider(chunk_delay_s=0.0),
                vlm_provider=MockVLMProvider(["unused"]),
                dispatch_json=lambda e: ev2.append(e),
                enqueue_binary_audio=_enq2,
                purge_turn_audio=lambda _t: 0,
                visual_context=VisualContextManager(),
            )
            c1.start()
            c2.start()
            try:
                u1 = CompletedUtterance(s1.session_id, 1, [_make_dummy_pkt()], 0, 100_000, 132_000, 0, 0, "hangover", False)
                u2 = CompletedUtterance(s2.session_id, 1, [_make_dummy_pkt()], 0, 100_000, 132_000, 0, 0, "hangover", False)
                await asyncio.gather(c1.handle_utterance(u1), c2.handle_utterance(u2))

                for _ in range(100):
                    if any(e.get("type") == "inference_error" for e in ev1) and frames2 and parse_tts_audio_frame(frames2[-1]).is_final:
                        break
                    await asyncio.sleep(0.01)

                assert any(e.get("type") == "inference_error" and "429" in str(e.get("error", "")) for e in ev1)
                assert frames2 and parse_tts_audio_frame(frames2[-1]).is_final is True
                assert not any(e.get("type") == "inference_error" for e in ev2)
            finally:
                await c1.stop()
                await c2.stop()

    asyncio.run(_run())


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_GROQ_TESTS") != "1",
    reason="Set RUN_LIVE_GROQ_TESTS=1 to run live Groq streaming test",
)
def test_live_groq_streaming_optional() -> None:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)
    cfg = InferenceConfig.from_env()
    if not cfg.text_llm_api_key:
        pytest.skip("GROQ_API_KEY / TEXT_LLM_API_KEY not configured")

    async def _run() -> None:
        llm = OpenAICompatibleTextLLMProvider(
            base_url=cfg.text_llm_base_url or "https://api.groq.com/openai/v1",
            api_key=cfg.text_llm_api_key,
            model=cfg.text_llm_model or "openai/gpt-oss-20b",
            timeout_s=cfg.text_llm_timeout_s,
            max_tokens=cfg.text_llm_max_tokens,
        )
        try:
            chunks = [
                c
                async for c in llm.stream_response(
                    TextLLMRequest("live", "t1", "r1", "Reply with exactly: Ready.")
                )
            ]
            assert chunks
            assert chunks[-1].is_final is True
            assert len("".join(c.delta for c in chunks).strip()) > 0
        finally:
            await llm.aclose()

    asyncio.run(_run())
